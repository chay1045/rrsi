"""The six tools of Appendix C. Each returns a string, or raises.

Raises are not crashes: graph.py turns them into an ``error:`` tool message so
the model can recover. ``answer`` is handled by graph.py because it ends the
episode, not by a function here.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

# The index modules are siblings and are imported the way evaluate.py imports
# them: by path, so the tool queries the same hybrid retrieval path Gate 2 measures.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "index"))
import build as index_build  # noqa: E402  (same directory: the table row model)
import search as index_search  # noqa: E402

from . import policy  # noqa: E402

DATA_DIR = Path(os.environ.get("AGORA_DATA", Path.home() / "work" / "agora-data"))
INDEX_DIR = (
    Path(os.environ.get("RRSI_CACHE_DIR", Path.home() / ".cache" / "rrsi"))
    / "agora"
    / "index"
)


@dataclass(frozen=True)
class Context:
    domain: str
    data_dir: Path = DATA_DIR
    index_dir: Path = INDEX_DIR

    @property
    def docs_dir(self) -> Path:
        return self.data_dir / "documents" / self.domain


def _slug(domain: str) -> str:
    # same formula as index/build.py's _slug; the index file is outside the tree
    return re.sub(r"[^a-z0-9]+", "-", domain.lower()).strip("-")


ADDRESS_COLUMNS = frozenset({"sheet", "row", "row_end"})


def _address_columns(con: sqlite3.Connection) -> set[str]:
    """Address columns of this index. Indexes built before issue #29 have none."""
    return {row[1] for row in con.execute("PRAGMA table_info(chunks)")}


def _citation(
    doc_path: str,
    line_start: int,
    line_end: int,
    sheet: str | None,
    row: int | None,
    row_end: int | None,
) -> str:
    """path:line_start-line_end (md), path!sheet:row[-row_end] (xlsx),
    path#row[-row_end] (csv)."""
    suffix = Path(doc_path).suffix.lower()
    if suffix == ".xlsx" and sheet is not None and row is not None:
        end = f"-{row_end}" if row_end is not None else ""
        return f"{doc_path}!{sheet}:{row}{end}"
    if suffix == ".csv" and row is not None:
        end = f"-{row_end}" if row_end is not None else ""
        return f"{doc_path}#{row}{end}"
    return f"{doc_path}:{line_start}-{line_end}"


def search_docs(query: str, k: int | None = None, ctx: Context = None) -> str:
    db = Path(ctx.index_dir) / f"{_slug(ctx.domain)}.sqlite"
    if not db.is_file():
        raise FileNotFoundError(
            f"no index for {ctx.domain!r} at {db}; run index/build.py"
        )
    requested = policy.K if k is None else int(k)
    k = min(max(requested, 1), policy.MAX_K)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        # The frozen search module resolves the per-run pin. The harness has no
        # switch; a dead service returns the RRF order and records the fallback.
        hits = index_search.hybrid_search_ranked(con, query, k)
        address = sorted(ADDRESS_COLUMNS & _address_columns(con))
        columns = ", ".join(["heading_path", "text", *address])
        blocks = []
        for position, (doc_path, line_start, line_end, score) in enumerate(hits, 1):
            found = con.execute(
                f"SELECT {columns} FROM chunks"
                " WHERE doc_path = ? AND line_start = ? AND line_end = ? LIMIT 1",
                (doc_path, line_start, line_end),
            ).fetchone()
            heading, text, *extra = (
                found if found else ("", "", *([None] * len(address)))
            )
            values = dict(zip(address, extra))
            snippet = text[: policy.SNIPPET_CHARS]
            if len(text) > policy.SNIPPET_CHARS:
                snippet += " ..."
            label = index_search.confidence(score)
            prefix = f"[{position}] {label} " if label else f"[{position}] "
            citation = _citation(
                doc_path,
                line_start,
                line_end,
                values.get("sheet"),
                values.get("row"),
                values.get("row_end"),
            )
            blocks.append(f"{prefix}{citation}\n{heading}\n{snippet}")
    finally:
        con.close()
    return "\n\n".join(blocks) or "(no hits)"


def _relative_document_path(path: str, ctx: Context) -> str:
    """Normalize the path forms models send into a path under ``docs_dir``.

    Accepted: ``/data/documents/<domain>/...``, ``documents/<domain>/...``,
    ``documents/...``, ``<domain>/...`` and a bare relative path. The domain is
    redundant because ``docs_dir`` already ends with it, so strip it (even
    when repeated). Any other absolute path is outside the domain.
    """
    value = str(path)
    absolute_root = f"/data/documents/{ctx.domain}"
    if value == absolute_root or value.startswith(absolute_root + "/"):
        value = value[len(absolute_root) :].lstrip("/")
    elif value.startswith("/"):
        raise ValueError(f"path outside the domain documents: {path}")
    if value.startswith("documents/"):
        value = value[len("documents/") :]
    while value.startswith(f"{ctx.domain}/"):
        value = value[len(ctx.domain) + 1 :]
    if value in {"", ".", "documents", ctx.domain, f"documents/{ctx.domain}"}:
        value = ""
    return value


def _document_target(path: str, ctx: Context) -> Path:
    root = Path(ctx.docs_dir).resolve()
    target = (root / _relative_document_path(path, ctx)).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"path outside the domain documents: {path}")
    return target


def read_file(
    path: str, start: int = 1, end: int | None = None, ctx: Context = None
) -> str:
    # Only the domain's documents: DATA_DIR also holds tasks/*.jsonl with the
    # answers, so the root is docs_dir and the search form is stripped first.
    target = _document_target(path, ctx)
    if target.suffix.lower() not in {".md", ".txt", ".csv", ".json"}:
        raise ValueError(f"{path} is not text; use read_table for a spreadsheet")
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(int(start or 1), 1)
    stop = min(int(end), len(lines)) if end else len(lines)
    if start > stop:
        return f"{path}: no lines {start}-{stop} (file has {len(lines)})"
    text = "\n".join(lines[start - 1 : stop])[: policy.READ_CHARS]
    return f"{path}:{start}-{stop}\n{text}"


def read_table(
    path: str,
    row: int,
    sheet: str | None = None,
    end: int | None = None,
    ctx: Context = None,
) -> str:
    """Table rows by address, one line for each row:
    'path!sheet:row: Column: value | Column: value' (xlsx)
    'path#record: Column: value | ...' (csv)."""
    target = _document_target(path, ctx)
    suffix = target.suffix.lower()
    if suffix not in {".xlsx", ".csv"}:
        raise ValueError(f"{path} is not a table (xlsx, csv); use read_file")
    if suffix == ".xlsx" and not sheet:
        raise ValueError(
            "sheet is required for an xlsx workbook and must be omitted for a csv file"
        )
    if suffix == ".csv" and sheet:
        raise ValueError(
            "sheet is required for an xlsx workbook and must be omitted for a csv file"
        )
    first = max(int(row or 1), 1)
    last = max(int(end), first) if end is not None else first
    cite_sheet = sheet if suffix == ".xlsx" else None
    lines = [
        f"{_citation(path, number, number, cite_sheet, number, None)}: {text}"
        for _, number, text in index_build.table_rows(target, sheet)
        if first <= number <= last
    ]
    if not lines:
        return f"{path}: no table rows {first}-{last}"
    output = "\n".join(lines)
    if len(output) > policy.READ_CHARS:
        output = output[: policy.READ_CHARS] + "\n... (truncated)"
    return output


def _workbooks(root: Path, target: Path, glob: str | None) -> list[Path]:
    """xlsx files to search: the target when it is one workbook; otherwise
    each workbook below the target that agrees with a simple glob.

    A discovered symlink is followed only when it stays under ``root``. The
    glob is matched against the basename or the path relative to ``target``
    with ``fnmatch`` (the subset ``grep`` documents: ``*``, ``?``, ``[]``).
    """
    if target.is_file():
        return [target] if target.suffix.lower() == ".xlsx" else []
    found = []
    for path in target.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".xlsx":
            continue
        if not path.resolve().is_relative_to(root):
            continue
        relative = path.relative_to(target).as_posix()
        if glob is not None and not (
            fnmatch.fnmatch(path.name, glob) or fnmatch.fnmatch(relative, glob)
        ):
            continue
        found.append(path)
    return sorted(found)


def _grep_workbook(rg: str, path: Path, pattern: str) -> list[str]:
    """Matching rows of one workbook as 'path!sheet:row: text'.

    Only the row text is searched, never the citation prefix. The rows are
    rendered with index_build.table_rows and sent to ripgrep on standard input
    (-n, -m policy.GREP_PER_FILE); the line number maps back to the row.
    """
    rows = list(index_build.table_rows(path))
    if not rows:
        return []
    done = subprocess.run(
        [
            rg,
            "-n",
            "--no-heading",
            "--color",
            "never",
            "-m",
            str(policy.GREP_PER_FILE),
            "--",
            pattern,
            "-",
        ],
        input="\n".join(text for _, _, text in rows),
        capture_output=True,
        text=True,
        errors="replace",
        timeout=policy.PY_TIMEOUT,
    )
    if done.returncode not in (0, 1):
        raise RuntimeError((done.stderr or "rg failed").strip())
    found = []
    for line in done.stdout.splitlines():
        number, separator, _ = line.partition(":")
        index = int(number) - 1 if separator and number.isdigit() else -1
        if 0 <= index < len(rows):
            sheet, row, text = rows[index]
            address = f"{path}!{sheet}:{row}" if sheet is not None else f"{path}#{row}"
            found.append(f"{address}: {text}")
    return found


def grep(
    pattern: str, glob: str = "*", path: str | None = None, ctx: Context = None
) -> str:
    rg = shutil.which("rg")
    if not rg:
        raise RuntimeError("ripgrep (rg) is not installed")
    root = Path(ctx.docs_dir).resolve()
    target = root
    if path:
        relative = _relative_document_path(path, ctx)
        target = (root / relative).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"path outside the domain documents: {path}")
        if target.is_file():
            glob = None  # a single file needs no glob filter
        elif not target.is_dir():
            # Not a real path: the model meant a filename pattern.
            glob = relative or glob
            target = root
    # A single-file target makes rg omit the filename unless forced.
    lines: list[str] = []
    if not (target.is_file() and target.suffix.lower() == ".xlsx"):
        command = [
            rg,
            "-n",
            "--with-filename",
            "--no-heading",
            "--color",
            "never",
            "-m",
            str(policy.GREP_PER_FILE),
        ]
        if glob:
            command += ["-g", glob]
        command += ["--", pattern, str(target)]
        try:
            done = subprocess.run(
                command,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=policy.PY_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"grep timed out after {policy.PY_TIMEOUT}s") from None
        if done.returncode not in (0, 1):
            raise RuntimeError((done.stderr or "rg failed").strip())
        lines = done.stdout.splitlines()
    # Ripgrep skips zipped workbooks, so render their rows and search those.
    started = time.monotonic()
    stopped = None
    for workbook in _workbooks(root, target, glob):
        if time.monotonic() - started > policy.PY_TIMEOUT:
            stopped = f"... workbook search stopped after {policy.PY_TIMEOUT}s"
            break
        try:
            lines.extend(_grep_workbook(rg, workbook, pattern))
        except subprocess.TimeoutExpired:
            stopped = f"... workbook search stopped after {policy.PY_TIMEOUT}s"
            break
        if len(lines) >= policy.GREP_HITS:
            break
    if not lines and not stopped:
        return "(no matches)"
    shown = lines[: policy.GREP_HITS]
    if len(lines) > len(shown):
        shown.append(f"... {len(lines) - len(shown)} more matching lines")
    if stopped:
        shown.append(stopped)
    return "\n".join(shown)


def _link_documents(root: Path, ctx: Context) -> None:
    # The episode scratch directory outlives one call, so the archive link is
    # created once and repaired only when it is missing or points elsewhere.
    link = root / "documents"
    target = Path(ctx.data_dir).resolve() / "documents"
    if link.is_symlink():
        try:
            if link.resolve() == target:
                return
        except (OSError, RuntimeError):
            pass
        link.unlink()
    elif link.exists():
        return
    link.symlink_to(target)


def python(code: str, ctx: Context = None) -> str:
    # shortcut: no sandbox here, so code runs with a writable host filesystem;
    # the Phase 3 docker shim owns real isolation. The scratch archive view at
    # least keeps documents/ the only visible path. cli.py pins AGORA_SCRATCH
    # for the episode so extracted data and notes.md survive between calls;
    # host tests without it keep the disposable fallback.
    keep = os.environ.get("AGORA_SCRATCH")
    disposable = None
    if keep:
        root = Path(keep).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve()
    else:
        disposable = tempfile.TemporaryDirectory(prefix="agora-py-")
        root = Path(disposable.name)
    # The child gets the stable archive path, not the private scratch switch.
    env = {**os.environ, "AGORA_DATA": str(root)}
    env.pop("AGORA_SCRATCH", None)
    try:
        _link_documents(root, ctx)
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            errors="replace",
            cwd=root,
            timeout=policy.PY_TIMEOUT,
            env=env,
        )
    finally:
        if disposable is not None:
            disposable.cleanup()
    output = done.stdout or ""
    if done.stderr:
        output += ("\n[stderr]\n" if output else "") + done.stderr
    if not output:
        output = "(no output)"
    if done.returncode:
        output = f"exit {done.returncode}\n{output}"
    return output[: policy.PY_CHARS]


def dispatch(name: str, args: dict, ctx: Context) -> str:
    if name in {"search_docs", "read_file", "read_table", "grep", "python"}:
        return globals()[name](**args, ctx=ctx)
    raise ValueError(f"unknown tool: {name}")


def _spec(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


ANSWER_SPEC = _spec(
    "answer",
    "Finish the episode with the final value. Call once, last. Format: submit "
    "the value only, with no label, explanation or surrounding text. Keep a "
    "unit, sign, separator or rounding only when the value itself needs it.",
    {"value": {"type": "string", "description": "the answer only"}},
    ["value"],
)

PYTHON_SPEC = _spec(
    "python",
    "Run python (pandas, numpy, scipy available) and return stdout. "
    "The process cwd is a scratch directory that lasts for the episode, so "
    "notes.md and other files survive between calls. The archive is at the "
    "AGORA_DATA path.",
    {"code": {"type": "string"}},
    ["code"],
)

# The tool list is fixed for the whole episode. The final phase restricts the
# choice with tool_choice instead: the template renders the declaration before
# the first message, so changing this list would invalidate the whole cache.
SPECS = [
    _spec(
        "search_docs",
        "Hybrid keyword and semantic search over the domain's documents. "
        "Returns path, line range, snippet and, when reranking is on, a "
        "high/low confidence per hit, with at most two chunks per document. "
        "Returns (no hits) when the best rerank score is too low. Table hits "
        "are cited as 'path!sheet:row' (xlsx) or 'path#record' (csv). Read "
        "them back with read_table.",
        {
            "query": {
                "type": "string",
                "description": "what to find, in the question's terms",
            },
            "k": {
                "type": "integer",
                "minimum": 1,
                "maximum": policy.MAX_K,
                "description": (
                    f"hits to return (default {policy.K}, max {policy.MAX_K})"
                ),
            },
        },
        ["query"],
    ),
    _spec(
        "read_file",
        "Read a line range of a text document from the archive. Paths come "
        "from search_docs and start with 'documents/'.",
        {
            "path": {"type": "string"},
            "start": {"type": "integer", "description": "first line, 1-based"},
            "end": {"type": "integer", "description": "last line, inclusive"},
        },
        ["path"],
    ),
    _spec(
        "read_table",
        "Read table rows of a spreadsheet by address. For an xlsx workbook pass "
        "path, sheet and row (the worksheet row number). For a csv file pass path "
        "and row only (the record number; a quoted multiline cell is one record). "
        "Each row returns as 'path!sheet:row: Column: value | Column: value' "
        "(xlsx) or 'path#record: ...' (csv). A search_docs range row-row_end maps "
        "to row plus end. Paths and addresses come from search_docs.",
        {
            "path": {"type": "string"},
            "row": {
                "type": "integer",
                "minimum": 1,
                "description": "first row: worksheet row (xlsx) or record (csv), 1-based",
            },
            "sheet": {"type": "string", "description": "worksheet name (xlsx only)"},
            "end": {
                "type": "integer",
                "minimum": 1,
                "description": "last row, inclusive (default: row)",
            },
        },
        ["path", "row"],
    ),
    _spec(
        "grep",
        "Regex search for lines across the domain's documents, with paths. "
        "Set path to search one file; a glob such as '*.md' is also accepted "
        "(workbook globs support only '*', '?', '[]'). Workbook (.xlsx) rows "
        "are searched too and cited as 'path!sheet:row'.",
        {
            "pattern": {"type": "string", "description": "regular expression"},
            "glob": {"type": "string", "description": "e.g. '*.md' (default all)"},
            "path": {
                "type": "string",
                "description": "one file path or a glob; default all documents",
            },
        },
        ["pattern"],
    ),
    PYTHON_SPEC,
    ANSWER_SPEC,
]
