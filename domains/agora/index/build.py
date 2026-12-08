"""Agora index builder: chunk markdown and tables, one hybrid SQLite db per domain.

    python3 domains/agora/index/build.py --domain "Finance & Economics" --embed

The default build writes two FTS5 tables: ``chunks_fts`` (``unicode61`` over the
text, the CJK copy and the canonical numbers) and ``chunks_trigram`` (``trigram``
over the text and the numbers), plus the ``chunks_vocab`` dictionary of the main
table. ``--embed`` also writes 768d EmbeddingGemma 2 vectors to the sqlite-vec
``chunk_vectors`` table, which the hybrid query path needs.

Not evolvable (PLAN.md appendix B): RRSI candidates run in git worktrees of this
repo and must never read or edit the index or its builder. The index lives in an
absolute cache dir for the same reason -- a file inside the worktree would be
rebuilt (or corrupted) by every candidate.

Chunker v5: the ``numbers`` column, the trigram table and the unicode61 tokenizer
are a hard schema break. The tables are rebuilt at the end of every domain
build, resumed or not.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import faulthandler
import hashlib
import io
import json
import os
import re
import resource
import sqlite3
import time
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import openpyxl
from openpyxl.utils import get_column_letter

from embed import (
    DIMS,
    EMBED_MAX_TOKENS,
    ChunkTokenizer,
    Embedder,
    EmbeddingGemma,
    EmbeddingGemmaTokenizer,
    check_vectors,
    document_text,
)

DATA_DIR = Path(os.environ.get("AGORA_DATA", Path.home() / "work" / "agora-data"))
DOCS_DIR = DATA_DIR / "documents"
INDEX_DIR = (
    Path(os.environ.get("RRSI_CACHE_DIR", Path.home() / ".cache" / "rrsi"))
    / "agora"
    / "index"
)

MIN_TOK, MAX_TOK, OVERLAP_TOK = 512, 800, 80
STRAY_TOK = 32  # footer/page-number leftovers, folded into a neighbour chunk
BREADCRUMB_CHARS = 200  # embedding title cap; long filenames would starve the text
CHUNKER_VERSION = 5  # v5 numbers column, trigram table, unicode61 FTS
LABEL_CHARS = 60  # longest header label in a rendered row
SUFFIXES = {".md": "md", ".xlsx": "xlsx", ".csv": "csv"}
HEADING = re.compile(r"^(#{1,6})\s+(\S.*?)\s*$")
CJK = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")  # numeric literal inside text

SCHEMA = """
DROP TABLE IF EXISTS chunks_vocab;
DROP TABLE IF EXISTS chunks_trigram;
DROP TABLE IF EXISTS chunks_fts;
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS meta;
CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE chunks (
    chunk_id INTEGER PRIMARY KEY,
    domain TEXT NOT NULL,
    doc_path TEXT NOT NULL,  -- "documents/<domain>/<file>", same form as tasks.reference_files
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    heading_path TEXT NOT NULL,
    text TEXT NOT NULL,  -- original text; what retrieval returns
    cjk TEXT NOT NULL,  -- cjk_split(text): searchable copy for CJK phrase queries
    numbers TEXT NOT NULL,  -- normalize_numbers(text): canonical numeric literals
    sheet TEXT,  -- xlsx worksheet of the chunk; NULL for md and csv
    row INTEGER,  -- first row of the chunk: worksheet row (xlsx), record (csv); NULL for md
    row_end INTEGER  -- last row of the chunk, same coordinate as row; NULL for md
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    text, cjk, numbers,
    content='chunks', content_rowid='chunk_id', tokenize='unicode61');
CREATE VIRTUAL TABLE chunks_trigram USING fts5(
    text, numbers, content='chunks', content_rowid='chunk_id', tokenize='trigram');
CREATE VIRTUAL TABLE chunks_vocab USING fts5vocab(chunks_fts, 'row');
"""

VECTOR_SCHEMA = f"""
DROP TABLE IF EXISTS chunk_vectors;
CREATE VIRTUAL TABLE chunk_vectors USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding float[{DIMS}] distance_metric=cosine
);
"""

VECTOR_BATCH = 128  # chunks per encode call; keeps peak memory flat
PROGRESS_SECONDS = 30.0  # one progress line per interval so a long embed is observable
SLOW_FILE_SECONDS = 5.0  # print a completion line for a file that takes this long


@dataclass(frozen=True)
class Unit:
    """One paragraph, heading or spreadsheet row, before packing."""

    heading_path: str
    line_start: int
    line_end: int
    text: str
    sheet: str | None = None  # xlsx worksheet; None for md and csv
    row: int | None = None  # worksheet row (xlsx) or csv record; None for md


@dataclass(frozen=True)
class Chunk:
    heading_path: str
    line_start: int
    line_end: int
    text: str
    sheet: str | None = None
    row: int | None = None
    row_end: int | None = None


def n_tokens(text: str, tokenizer: ChunkTokenizer) -> int:
    """Real token count from the embedder's tokenizer."""
    return len(tokenizer.spans(text))


def cjk_split(text: str) -> str:
    """Space-separate CJK characters into the `cjk` column.

    unicode61 keeps a whole CJK run as one token, so 动力电池储能 would never
    match a query for 储能. A spaced copy makes any substring a phrase match:
    query `cjk:"<cjk_split(term)>"`, e.g. cjk:"储 能". Latin words and numbers
    are already in `text`, so only the CJK characters are copied here.
    """
    return " ".join(CJK.findall(text))


def canonical_number(raw: str) -> str:
    """One numeric literal in a comparable form.

    Both separators: the last is the decimal separator.
    One separator: three digits on the right with at most three digits on the
    left is a thousands group; otherwise it is a decimal separator.
    The fraction drops trailing zeros. ``1,234`` and ``1.234`` are ambiguous
    and both read as ``1234``; the raw form stays searchable through the legacy
    OR fallback.
    """
    if "." in raw and "," in raw:
        decimal = "." if raw.rfind(".") > raw.rfind(",") else ","
    elif "." in raw or "," in raw:
        separator = "." if "." in raw else ","
        groups = raw.split(separator)
        if all(len(group) == 3 for group in groups[1:]) and len(groups[0]) <= 3:
            return "".join(groups)
        decimal = separator
    else:
        return raw
    thousands = "," if decimal == "." else "."
    integer, _, fraction = raw.replace(thousands, "").rpartition(decimal)
    fraction = fraction.rstrip("0")
    return f"{integer}.{fraction}" if fraction else integer


def normalize_numbers(text: str) -> str:
    """Space-separated canonical numbers of ``text``, first occurrence order."""
    numbers: dict[str, None] = {}
    for match in NUMBER.finditer(text):
        numbers.setdefault(canonical_number(match.group()), None)
    return " ".join(numbers)


def breadcrumb(*parts: str) -> str:
    """Join a title and its headings, keeping the deepest 200 characters.

    Some filenames are longer than a chunk. The title is also the embedding
    prefix, so an uncapped path can eat the whole 1024-token window. Keep the
    tail: the section heading matters more than the file name.
    """
    text = " > ".join(parts)
    if len(text) <= BREADCRUMB_CHARS:
        return text
    return "…" + text[-(BREADCRUMB_CHARS - 1) :]


def _md_units(text: str, title: str) -> Iterator[Unit]:
    """Split markdown on headings and blank lines; each unit keeps a breadcrumb."""
    lines = text.splitlines()
    path: list[tuple[int, str]] = []
    block: list[str] = []
    start = 0

    def crumbs() -> str:
        return breadcrumb(title, *(heading for _, heading in path))

    def take(end: int) -> Unit | None:
        nonlocal block
        if not block:
            return None
        unit = Unit(crumbs(), start, end, "\n".join(block))
        block = []
        return unit

    for lineno, line in enumerate(lines, 1):
        heading = HEADING.match(line)
        if heading or not line.strip():
            unit = take(lineno - 1)
            if unit:
                yield unit
            if heading:
                level, head = len(heading.group(1)), heading.group(2)
                path[:] = [p for p in path if p[0] < level] + [(level, head)]
                yield Unit(crumbs(), lineno, lineno, head)
            continue
        if not block:
            start = lineno
        block.append(line)
    unit = take(len(lines))
    if unit:
        yield unit


def load_workbook(path: Path) -> openpyxl.Workbook:
    """Read-only, data-only workbook. Drops xl/styles.xml when openpyxl
    cannot parse it (the OECD export)."""
    try:
        return openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception:
        # One OECD export has a stylesheet openpyxl cannot parse (a Fill with no
        # patternType); styles carry no cell values, so read the zip without it.
        buf = io.BytesIO()
        with zipfile.ZipFile(path) as src, zipfile.ZipFile(buf, "w") as out:
            for item in src.infolist():
                if item.filename != "xl/styles.xml":
                    out.writestr(item, src.read(item.filename))
        buf.seek(0)
        return openpyxl.load_workbook(buf, read_only=True, data_only=True)


def cell_text(value: object) -> str:
    """One line of text: whitespace collapsed, NUL removed. "" for a blank cell."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).replace("\x00", "")).strip()


def _number(value: object) -> float | None:
    """An int or a float (not a bool) as a number, or text that float() accepts
    after the removal of ',' and NBSP."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = cell_text(value)
    if not text:
        return None
    try:
        return float(text.replace(",", "").replace("\u00a0", ""))
    except ValueError:
        return None


def is_label_cell(value: object) -> bool:
    """A year (a number from 1800 to 2200), or text with a letter or a digit
    that is not a number. '-', '…' and a blank cell are not label cells."""
    number = _number(value)
    if number is not None:
        return 1800 <= number <= 2200
    return any(char.isalnum() for char in cell_text(value))


def is_header_line(cells: Sequence[object]) -> bool:
    """True when at least two cells are non-blank and each is a label cell."""
    values = [cell for cell in cells if cell_text(cell)]
    return len(values) >= 2 and all(is_label_cell(cell) for cell in values)


def is_value_row(cells: Sequence[object]) -> bool:
    """True when at least two cells are numbers and one of them is not a year."""
    numbers = [number for number in map(_number, cells) if number is not None]
    return len(numbers) >= 2 and any(not 1800 <= number <= 2200 for number in numbers)


def header_labels(lines: Sequence[Sequence[object]]) -> list[str]:
    """Labels of one to three header lines, top line first.

    A column without a label cell keeps its column letter. A label longer than
    LABEL_CHARS is cut with a leading ellipsis."""
    width = max((len(line) for line in lines), default=0)
    labels = []
    for index in range(width):
        parts = [
            cell_text(line[index])
            for line in lines
            if index < len(line) and is_label_cell(line[index])
        ]
        label = " ".join(parts) if parts else get_column_letter(index + 1)
        labels.append(
            label if len(label) <= LABEL_CHARS else "…" + label[-(LABEL_CHARS - 1) :]
        )
    return labels


def row_text(labels: Sequence[str], cells: Sequence[object]) -> str:
    """'Country: France | 2019: 1.2'. Blank cells are dropped."""
    parts = []
    for index, cell in enumerate(cells):
        text = cell_text(cell)
        if not text:
            continue
        label = labels[index] if index < len(labels) else get_column_letter(index + 1)
        parts.append(f"{label}: {text}")
    return " | ".join(parts)


def _header_lines_above(recent: Sequence[Sequence[object]]) -> list[Sequence[object]]:
    """Header lines of the up to four non-blank rows above a data row, top first."""
    lines: list[Sequence[object]] = []
    for cells in reversed(recent):
        if is_value_row(cells):
            break
        if is_header_line(cells):
            lines.insert(0, cells)
            if len(lines) == 3:
                break
    return lines


def _labels_align(lines: Sequence[Sequence[object]], data: Sequence[object]) -> bool:
    """True when a label cell is above a number of the data row."""
    for line in lines:
        for index, cell in enumerate(line):
            if (
                index < len(data)
                and is_label_cell(cell)
                and _number(data[index]) is not None
            ):
                return True
    return False


def _rendered(rows: Iterator[Sequence[object]]) -> Iterator[tuple[int, str]]:
    """(row number, text) for each non-blank row, binding the current header labels."""
    labels: list[str] = []
    recent: list[Sequence[object]] = []
    for number, cells in enumerate(rows, 1):
        cells = tuple(cells)
        if is_value_row(cells):
            lines = _header_lines_above(recent)
            if lines and _labels_align(lines, cells):
                labels = header_labels(lines)
        text = row_text(labels, cells)
        if text:
            yield number, text
            recent = [*recent, cells][-4:]


def table_rows(
    path: Path, sheet: str | None = None
) -> Iterator[tuple[str | None, int, str]]:
    """(sheet, row, text) for each non-blank row, in file order.

    xlsx: all sheets in workbook order, or ``sheet`` only. ``row`` is the
    1-based worksheet row. An unknown sheet raises ValueError.
    csv: ``sheet`` is None. ``row`` is the csv.reader record number, so a
    quoted multiline cell stays on one record.

    Header rule: the labels start as column letters. For each data row (two or
    more numbers, one of them not a year), the up to four non-blank rows above
    it are examined, and the search stops at the next data row. The header
    lines (at most three) become the labels when one label cell is above a
    number of the data row. Titles, units, section labels and row numbers do
    not stop the search. The labels change again at each later data row with
    header lines above it (stacked tables).

    Limits: a table with fewer than two numbers in each data row keeps the
    column letters; a header line more than four non-blank rows above its
    first data row is not found; a label is cut at LABEL_CHARS characters; a
    multi-cell title row directly above data can be adopted as a header (the
    corpus has one-cell titles).
    """
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        wb = load_workbook(path)
        names = list(wb.sheetnames)
        if sheet is not None and sheet not in names:
            raise ValueError(
                f"{path}: no sheet {sheet!r}; choose from: {', '.join(names)}"
            )
        for name in names if sheet is None else [sheet]:
            for number, text in _rendered(wb[name].iter_rows(values_only=True)):
                yield name, number, text
        return
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for number, text in _rendered(csv.reader(handle)):
            yield None, number, text


def _csv_units(path: Path) -> Iterator[Unit]:
    for _, record, text in table_rows(path):
        yield Unit(breadcrumb(path.stem), record, record, text, None, record)


def _xlsx_units(path: Path) -> Iterator[Unit]:
    # One counter over the non-blank rows of all sheets keeps a chunk range
    # sane when a sheet is small; `row` is the worksheet row.
    for lineno, (sheet, row, text) in enumerate(table_rows(path), 1):
        yield Unit(
            breadcrumb(f"{path.stem} > {sheet}"), lineno, lineno, text, sheet, row
        )


def _units(path: Path) -> Iterator[Unit]:
    suffix = path.suffix.lower()
    if suffix == ".md":
        yield from _md_units(
            path.read_text(encoding="utf-8", errors="replace"), path.stem
        )
    elif suffix == ".csv":
        yield from _csv_units(path)
    elif suffix == ".xlsx":
        yield from _xlsx_units(path)


def _newlines(text: str) -> list[int]:
    return [i for i, char in enumerate(text) if char == "\n"]


def _slice(unit: Unit, start: int, end: int, newlines: list[int] | None = None) -> Unit:
    """One character slice of a unit, with line numbers clamped to its own span.

    A csv record index is not a line number, so the clamp keeps a split row on
    its record's line.
    """
    piece = unit.text[start:end]
    if newlines is None:
        newlines = _newlines(unit.text)
    first = min(unit.line_end, unit.line_start + bisect.bisect_right(newlines, start))
    last = min(unit.line_end, first + piece.count("\n"))
    return Unit(unit.heading_path, first, last, piece.strip(), unit.sheet, unit.row)


def _fit(unit: Unit, tokenizer: ChunkTokenizer) -> Iterator[Unit]:
    """Cut an oversized unit into MAX_TOK windows with OVERLAP_TOK of overlap."""
    spans = tokenizer.spans(unit.text)
    if len(spans) <= MAX_TOK:
        yield unit
        return
    newlines = _newlines(unit.text)
    step = MAX_TOK - OVERLAP_TOK
    for start in range(0, len(spans), step):
        end = min(start + MAX_TOK, len(spans))
        piece = _slice(unit, spans[start][0], spans[end - 1][1], newlines)
        # Re-tokenizing a sliced substring can differ at its boundaries (a
        # stripped leading space may split differently), so trim until it fits.
        while n_tokens(piece.text, tokenizer) > MAX_TOK:
            sub = tokenizer.spans(piece.text)
            cut = sub[MAX_TOK - 1][1]
            if cut >= len(piece.text):
                # A rare character can fall back to several byte tokens that
                # share its whole span, all at the end. Taking the token end
                # then makes no progress and the loop never ends (issue #28):
                # cut at its start, or at least one code point, to advance.
                cut = sub[MAX_TOK - 1][0]
            if cut >= len(piece.text):
                cut = len(piece.text) - 1
            piece = _slice(piece, 0, cut)
        yield piece
        if end == len(spans):
            break


def _tail(group: list[Unit], tokenizer: ChunkTokenizer) -> list[Unit]:
    """The units to repeat at the start of the next chunk: about OVERLAP_TOK.

    Whole trailing units are used while they fit. A final unit larger than the
    window contributes its last OVERLAP_TOK tokens, so a paragraph boundary
    still gets the stated overlap.
    """
    tail: list[Unit] = []
    for unit in reversed(group):
        spans = tokenizer.spans(unit.text)
        if tail:
            if (
                n_tokens("\n\n".join(u.text for u in [unit, *tail]), tokenizer)
                > OVERLAP_TOK
            ):
                break
            tail.insert(0, unit)
            continue
        if len(spans) <= OVERLAP_TOK:
            tail.insert(0, unit)
            continue
        tail = [_slice(unit, spans[-OVERLAP_TOK][0], spans[-1][1])]
        break
    return tail


def _size(group: list[Unit], tokenizer: ChunkTokenizer) -> int:
    return n_tokens("\n\n".join(u.text for u in group), tokenizer)


def chunks(units: list[Unit], tokenizer: ChunkTokenizer) -> list[Chunk]:
    """Pack units into 512-800 real-token chunks, flushing at headings once full.

    Every flush starts the next chunk with the previous chunk's trailing
    OVERLAP_TOK tokens. ``overlap_n`` marks those units so the heading rule and
    MIN_TOK measure only the chunk's own new content. A chunk never crosses a
    sheet: the flush at a sheet change drops the overlap tail.
    """
    groups: list[list[Unit]] = []
    group: list[Unit] = []
    overlap_n = 0
    for unit in (piece for original in units for piece in _fit(original, tokenizer)):
        if not any(c.isalnum() for c in unit.text):  # "---" rules, page separators
            continue
        if not group:
            group, overlap_n = [unit], 0
            continue
        own = group[overlap_n:]
        heading_break = (
            _size(own, tokenizer) >= MIN_TOK
            and unit.heading_path != own[-1].heading_path
        )
        sheet_break = unit.sheet is not None and unit.sheet != own[-1].sheet
        if (
            not heading_break
            and not sheet_break
            and _size(group + [unit], tokenizer) <= MAX_TOK
        ):
            group.append(unit)
            continue
        groups.append(group)
        tail = [] if sheet_break else _tail(group, tokenizer)
        while tail and _size(tail + [unit], tokenizer) > MAX_TOK:
            tail.pop(0)
        group, overlap_n = tail + [unit], len(tail)
    if group:
        groups.append(group)

    return [
        Chunk(
            max(g, key=lambda u: n_tokens(u.text, tokenizer)).heading_path,
            g[0].line_start,
            g[-1].line_end,
            "\n\n".join(u.text for u in g),
            g[0].sheet,
            g[0].row,
            g[-1].row,
        )
        for g in _fold_strays(groups, tokenizer)
    ]


def _fold_strays(
    groups: list[list[Unit]], tokenizer: ChunkTokenizer
) -> list[list[Unit]]:
    """Fold footer-sized chunks into a neighbour of the same sheet."""
    out: list[list[Unit]] = []
    for i, group in enumerate(groups):
        if _size(group, tokenizer) < STRAY_TOK:
            sheet = group[0].sheet
            if (
                i + 1 < len(groups)
                and groups[i + 1][0].sheet == sheet
                and _size(group + groups[i + 1], tokenizer) <= MAX_TOK
            ):
                groups[i + 1] = group + groups[i + 1]
                continue
            if (
                out
                and out[-1][0].sheet == sheet
                and _size(out[-1] + group, tokenizer) <= MAX_TOK
            ):
                out[-1].extend(group)
                continue
        out.append(group)
    return out


def _slug(domain: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", domain.lower()).strip("-")


def load_vec(con: sqlite3.Connection) -> None:
    """Load the sqlite-vec extension on this connection, once."""
    try:
        con.execute("SELECT vec_version()").fetchone()
        return
    except sqlite3.OperationalError:
        pass
    try:
        import sqlite_vec
    except ImportError as exc:
        raise RuntimeError(
            "sqlite-vec is not installed; pip install sqlite-vec"
        ) from exc
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)


def _write_vectors(
    con: sqlite3.Connection, embedder: Embedder, pending: list[tuple[int, str, str]]
) -> None:
    """Embed one batch and insert it. Raises before a poisoned row is written."""
    if int(getattr(embedder, "dims", 0)) != DIMS:
        raise ValueError(
            f"embedder dims {getattr(embedder, 'dims', None)}, expected {DIMS}"
        )
    texts = [text for _, _, text in pending]
    titles = [title for _, title, _ in pending]
    vectors = check_vectors(embedder.encode_documents(texts, titles), len(pending))
    con.executemany(
        "INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (?, ?)",
        [
            (chunk_id, vector.tobytes())
            for (chunk_id, _, _), vector in zip(pending, vectors)
        ],
    )


def _embedder_id(embedder: Embedder | None) -> str:
    if embedder is None:
        return "fts-only"
    return getattr(embedder, "id", type(embedder).__name__)


def build_key(root: Path, tokenizer: ChunkTokenizer, embedder: Embedder | None) -> str:
    """Hash everything that can change the stored chunks or vectors.

    The key covers the corpus bytes, the chunker version and parameters, the
    tokenizer file (its ``id`` includes a hash), the embedder id and the dims.
    A rebuild with the same key must reproduce the same chunks and vectors;
    record it with the run so a later index can be traced back.
    """
    facts = {
        "chunker_version": CHUNKER_VERSION,
        "min_tok": MIN_TOK,
        "max_tok": MAX_TOK,
        "overlap_tok": OVERLAP_TOK,
        "stray_tok": STRAY_TOK,
        "embed_max_tokens": EMBED_MAX_TOKENS,
        "tokenizer": tokenizer.id,
        "embedder": _embedder_id(embedder),
        "dims": DIMS,
    }
    digest = hashlib.sha256(json.dumps(facts, sort_keys=True).encode())
    for path in sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES
    ):
        digest.update(f"{path.relative_to(root).as_posix()}\0".encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _log_progress(
    domain: str,
    done_files: int,
    n_files: int,
    done_bytes: int,
    total_bytes: int,
    chunks: int,
    started: float,
    embedding: bool,
    last_path: Path | None = None,
) -> None:
    """One progress line: files, bytes, chunks, rate and a byte-fraction ETA."""
    elapsed = time.perf_counter() - started
    fraction = done_bytes / total_bytes if total_bytes else 1.0
    rate = chunks / elapsed if elapsed else 0.0
    eta = elapsed * (1 - fraction) / fraction if 0 < fraction < 1 else 0.0
    current = f" last {last_path.name[:60]}" if last_path is not None else ""
    print(
        f"{domain}: {'embed' if embedding else 'fts'} "
        f"{done_files}/{n_files} files, {fraction * 100:5.1f}% bytes, "
        f"{chunks} chunks, {rate:.1f} chunks/s, {elapsed / 60:.1f} min, "
        f"ETA {eta / 60:.1f} min{current}",
        flush=True,
    )


def _has_committed_chunks(path: Path) -> bool:
    try:
        con = sqlite3.connect(path)
        try:
            return con.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is not None
        finally:
            con.close()
    except sqlite3.DatabaseError:
        return False


def build_domain(
    domain: str,
    docs_dir: Path = DOCS_DIR,
    index_dir: Path = INDEX_DIR,
    embedder: Embedder | None = None,
    tokenizer: ChunkTokenizer | None = None,
) -> tuple[dict[str, int], int, Path, str]:
    """(re)build one domain's index from scratch; return (counts, chunks, db, key).

    With ``embedder``, also write 768d document vectors to the ``chunk_vectors``
    sqlite-vec table. The vector batch is finite-checked before insertion; a
    NaN or Inf aborts the build and leaves the previous database untouched.

    ``tokenizer`` defaults to the embedder's own tokenizer, so chunk sizes are
    real model tokens, not the old 4-chars estimate. Every chunk must fit
    ``EMBED_MAX_TOKENS`` (including the document prefix); a violation aborts
    the build instead of writing a tail the model cannot see.
    """
    root = Path(docs_dir) / domain
    if not root.is_dir():
        raise SystemExit(f"no domain directory: {root}")
    tokenizer = tokenizer or EmbeddingGemmaTokenizer()
    key = build_key(root, tokenizer, embedder)

    db_path = Path(index_dir) / f"{_slug(domain)}.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_name(db_path.name + ".tmp")

    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES
    )
    file_bytes = {
        f"documents/{domain}/{p.relative_to(root).as_posix()}": p.stat().st_size
        for p in files
    }
    total_bytes = sum(file_bytes.values())

    # A crash leaves the tmp database with every committed file. Resume only
    # when its build key matches; otherwise it is a different corpus or
    # chunker and must start over.
    resume = False
    if tmp_path.exists():
        try:
            probe = sqlite3.connect(tmp_path)
            try:
                meta = dict(probe.execute("SELECT key, value FROM meta").fetchall())
            finally:
                probe.close()
            resume = meta.get("build_key") == key
        except sqlite3.DatabaseError:
            resume = False
        if not resume:
            tmp_path.unlink(missing_ok=True)

    counts = {"md": 0, "xlsx": 0, "csv": 0}
    total = 0
    done_files = 0
    done_bytes = 0
    last_report = time.perf_counter()
    started_domain = last_report
    pending: list[tuple[int, str, str]] = []
    print(
        f"{domain}: {len(files)} files, {total_bytes / 1e6:.1f} MB, "
        f"chunker v{CHUNKER_VERSION}, tokenizer {tokenizer.id}, {DIMS}d",
        flush=True,
    )
    con = sqlite3.connect(tmp_path)
    try:
        if not resume:
            con.executescript(SCHEMA)
            con.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                [
                    ("build_key", key),
                    ("chunker_version", str(CHUNKER_VERSION)),
                    ("tokenizer", tokenizer.id),
                    ("embedder", _embedder_id(embedder)),
                    ("max_tok", str(MAX_TOK)),
                    ("overlap_tok", str(OVERLAP_TOK)),
                    ("embed_max_tokens", str(EMBED_MAX_TOKENS)),
                    ("dims", str(DIMS)),
                ],
            )
        if embedder is not None:
            load_vec(con)
            tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master")}
            if "chunk_vectors" not in tables:
                con.executescript(VECTOR_SCHEMA)

        existing = {
            row[0] for row in con.execute("SELECT DISTINCT doc_path FROM chunks")
        }
        done_files = len(existing)
        done_bytes = sum(file_bytes.get(doc, 0) for doc in existing)
        total = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
        next_id = (
            con.execute("SELECT COALESCE(MAX(chunk_id), 0) FROM chunks").fetchone()[0]
            or 0
        ) + 1
        for doc in existing:
            kind = SUFFIXES.get(Path(doc).suffix.lower())
            if kind in counts:
                counts[kind] += 1
        if resume:
            print(f"{domain}: resuming {done_files} committed files", flush=True)

        for path in files:
            kind = SUFFIXES.get(path.suffix.lower())
            doc_path = f"documents/{domain}/{path.relative_to(root).as_posix()}"
            if doc_path in existing:
                continue
            file_started = time.perf_counter()
            print(
                f"{domain}: file {done_files + 1}/{len(files)} "
                f"({path.stat().st_size / 1e6:.1f} MB) {path.name[:100]}",
                flush=True,
            )
            rows = []
            for chunk in chunks(list(_units(path)), tokenizer):
                size = n_tokens(
                    document_text(chunk.heading_path, chunk.text), tokenizer
                )
                if size > EMBED_MAX_TOKENS:
                    raise ValueError(
                        f"{doc_path}:{chunk.line_start}: chunk is {size} tokens, "
                        f"embedder window is {EMBED_MAX_TOKENS}"
                    )
                rows.append(
                    (
                        next_id,
                        domain,
                        doc_path,
                        chunk.line_start,
                        chunk.line_end,
                        chunk.heading_path,
                        chunk.text,
                        cjk_split(chunk.text),
                        normalize_numbers(chunk.text),
                        chunk.sheet,
                        chunk.row,
                        chunk.row_end,
                    )
                )
                if embedder is not None:
                    pending.append((next_id, chunk.heading_path, chunk.text))
                    if len(pending) >= VECTOR_BATCH:
                        _write_vectors(con, embedder, pending)
                        pending.clear()
                next_id += 1
            con.executemany(
                "INSERT INTO chunks (chunk_id, domain, doc_path, line_start,"
                " line_end, heading_path, text, cjk, numbers, sheet, row, row_end)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            if embedder is not None and pending:
                _write_vectors(con, embedder, pending)
                pending.clear()
            # Commit per file: a crash keeps every file that reached this point,
            # and resume skips it. The chunks and their vectors move together.
            con.commit()
            counts[kind] += 1
            total += len(rows)
            took = time.perf_counter() - file_started
            if took >= SLOW_FILE_SECONDS:
                print(f"{domain}: done {path.name[:80]} in {took:.1f}s", flush=True)
            done_files += 1
            done_bytes += path.stat().st_size
            now = time.perf_counter()
            if now - last_report >= PROGRESS_SECONDS:
                _log_progress(
                    domain,
                    done_files,
                    len(files),
                    done_bytes,
                    total_bytes,
                    total,
                    started_domain,
                    embedder is not None,
                    path,
                )
                last_report = now
        if pending:
            _write_vectors(con, embedder, pending)
        con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
        con.execute("INSERT INTO chunks_trigram(chunks_trigram) VALUES ('rebuild')")
        con.commit()
    except BaseException:
        con.close()
        # Keep committed files so the next run resumes. Drop a tmp that never
        # committed a file, so a poisoned first batch leaves no database.
        if not _has_committed_chunks(tmp_path):
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        con.close()
    tmp_path.replace(db_path)
    _log_progress(
        domain,
        done_files,
        len(files),
        done_bytes,
        total_bytes,
        total,
        started_domain,
        embedder is not None,
        files[-1] if files else None,
    )
    return counts, total, db_path, key


def main(argv: list[str] | None = None) -> None:
    # Print a Python traceback on SIGSEGV/SIGABRT instead of exiting silently.
    # Do not dump periodically: a repeated dump can interrupt a long CUDA call.
    faulthandler.enable()

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--domain",
        action="append",
        metavar="NAME",
        help="exact domain directory name; repeatable; default: all",
    )
    ap.add_argument("--docs-dir", type=Path, default=DOCS_DIR)
    ap.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    ap.add_argument(
        "--embed",
        action="store_true",
        help="also write 768d EmbeddingGemma 2 vectors (sqlite-vec)",
    )
    args = ap.parse_args(argv)

    if not args.docs_dir.is_dir():
        ap.error(f"no documents dir: {args.docs_dir} (set AGORA_DATA or --docs-dir)")
    all_domains = sorted(p.name for p in args.docs_dir.iterdir() if p.is_dir())
    domains = args.domain or all_domains
    for domain in domains:
        if domain not in all_domains:
            ap.error(
                f"unknown domain {domain!r}; choose from: {', '.join(all_domains)}"
            )

    embedder = EmbeddingGemma() if args.embed else None
    if embedder is not None:
        print(embedder.describe(), flush=True)

    started_all = time.perf_counter()
    totals = {"md": 0, "xlsx": 0, "csv": 0}
    total_chunks = 0
    for domain in domains:
        started = time.perf_counter()
        counts, n_chunks, db_path, key = build_domain(
            domain, args.docs_dir, args.index_dir, embedder
        )
        elapsed = time.perf_counter() - started
        print(
            f"{domain}: {counts['md']} md + {counts['xlsx']} xlsx + {counts['csv']} csv"
            f" -> {n_chunks} chunks in {elapsed:.1f}s -> {db_path}"
            f" (build key {key})",
            flush=True,
        )
        for kind in totals:
            totals[kind] += counts[kind]
        total_chunks += n_chunks
    if len(domains) > 1:
        elapsed = time.perf_counter() - started_all
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(
            f"total: {totals['md']} md + {totals['xlsx']} xlsx + {totals['csv']} csv"
            f" -> {total_chunks} chunks in {len(domains)} domains,"
            f" {elapsed:.1f}s, peak RSS {peak_mb:.0f} MiB",
            flush=True,
        )


if __name__ == "__main__":
    main()
