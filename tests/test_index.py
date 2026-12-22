"""Issue #03: markdown/table chunker + SQLite FTS5 builder.

python3 -m pytest -q tests/test_index.py
"""

import os
import re
import shutil
import sqlite3
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import openpyxl
import pytest

AGORA = Path(__file__).resolve().parents[1] / "domains" / "agora"
sys.path.insert(0, str(AGORA / "index"))

spec = spec_from_file_location("agora_index_build", AGORA / "index" / "build.py")
build = module_from_spec(spec)
sys.modules[spec.name] = build  # dataclasses looks its own module up here
spec.loader.exec_module(build)

import embed  # noqa: E402  (index/ is on sys.path)
import rerank  # noqa: E402
import search  # noqa: E402
import timing  # noqa: E402


class WordTokenizer:
    """Deterministic tokenizer: one token per whitespace-separated word."""

    id = "word-test"

    @staticmethod
    def spans(text):
        return [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]


TOKENIZER = (
    Path(os.environ.get("AGORA_EMBEDDER") or Path.home() / "Models" / "embeddinggemma2")
    / "tokenizer.json"
)


class ByteFallbackTokenizer:
    """One token per character, except the last three share the final span.

    A rare CJK character has no vocabulary entry, so the real tokenizer emits
    several byte-fallback tokens with the same offsets. When the window ends
    on that character, every trim used the shared end offset and made no
    progress: the old ``_fit`` loop never terminated.
    """

    id = "byte-fallback-test"

    @staticmethod
    def spans(text):
        spans = [(i, i + 1) for i in range(len(text))]
        if len(spans) >= 3:
            spans[-3:] = [(len(text) - 1, len(text))] * 3
        return spans


class FakeEmbedder:
    """Deterministic 768d vectors: dim 0 means 'zebra', dim 1 means 'alpha'."""

    dims = build.DIMS

    @staticmethod
    def vector(text: str) -> np.ndarray:
        vector = np.zeros(build.DIMS, dtype=np.float32)
        vector[0] = 1.0 if "zebra" in text else 0.0
        vector[1] = 1.0 if "alpha" in text else 0.0
        if not vector.any():
            vector[2] = 1.0
        norm = np.linalg.norm(vector)
        return vector / norm

    def encode_documents(self, texts, titles):
        return np.stack([self.vector(text) for text in texts])

    def encode_queries(self, texts):
        return np.stack([self.vector(text) for text in texts])


class NanEmbedder(FakeEmbedder):
    def encode_documents(self, texts, titles):
        return np.full((len(texts), build.DIMS), np.nan, dtype=np.float32)


def _built(tmp_path, files):
    """Build a real v5 index from ``{name: text}`` and return ``(con, db)``."""
    docs = tmp_path / "docs"
    root = docs / "Test Domain"
    root.mkdir(parents=True)
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    _, _, db, _ = build.build_domain(
        "Test Domain", docs, tmp_path / "index", tokenizer=WordTokenizer()
    )
    return sqlite3.connect(db), db


def _small_workbook(path: Path) -> Path:
    """Four sheets: header binding, a misaligned header, a tiny and a text sheet."""
    wb = openpyxl.Workbook()
    data = wb.active
    data.title = "Data"
    for row in (
        ("Title",),
        ("Unit",),
        ("Country", 2019, 2020),
        (None, "First quarter", None),
        ("France", 1.2, 1.3),
        ("Germany", 0.4, 0.5),
    ):
        data.append(row)
    blocks = wb.create_sheet("Blocks")
    for row in (("Group", "Label"), ("North", "FY2023"), (None, None, 3.5, 4.5)):
        blocks.append(row)
    wb.create_sheet("Tiny").append(("lonely text",))
    notes = wb.create_sheet("Notes")
    for row in (("note one", "alpha"), ("note two", "beta"), ("note three", "gamma")):
        notes.append(row)
    wb.save(path)
    return path


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("1,234.5", "1234.5"),
        ("1.234,5", "1234.5"),
        ("477,7", "477.7"),
        ("1,000.00", "1000"),
        ("221,234.50", "221234.5"),
        ("2024", "2024"),
        ("12345.678", "12345.678"),
        ("98.9", "98.9"),
        ("1,234", "1234"),
    ],
)
def test_canonical_number_forms(raw, canonical):
    assert build.canonical_number(raw) == canonical


def test_normalize_numbers_keeps_first_occurrence():
    assert build.normalize_numbers("1,234.5 then 1234.5 and 477,7") == "1234.5 477.7"


def test_build_domain_chunks_and_fts(tmp_path):
    tokenizer = WordTokenizer()
    docs = tmp_path / "docs"
    root = docs / "Test Domain"
    root.mkdir(parents=True)
    para = "alpha beta gamma delta " * 60  # 240 word tokens
    (root / "a.md").write_text(
        "# Intro\n\n" + "\n\n".join([para] * 12) + "\n\n## Tail\n\nzebra 12345.678\n",
        encoding="utf-8",
    )
    (root / "t.csv").write_text("year,value\n2024,12345.678\n", encoding="utf-8")
    (root / "c.md").write_text(
        "# 报告\n\n动力电池储能出货高增，同比+98.9%。\n\n---\n\n114\n", encoding="utf-8"
    )

    counts, n_chunks, db, key = build.build_domain(
        "Test Domain", docs, tmp_path / "index", tokenizer=tokenizer
    )

    assert counts == {"md": 2, "xlsx": 0, "csv": 1}
    assert re.fullmatch(r"[0-9a-f]{64}", key)
    con = sqlite3.connect(db)
    rows = con.execute(
        "SELECT doc_path, line_start, line_end, heading_path, text, sheet, row,"
        " row_end FROM chunks"
    ).fetchall()

    md = [r for r in rows if r[0].endswith("/a.md")]
    sizes = [build.n_tokens(r[4], tokenizer) for r in md]
    assert md and max(sizes) <= build.MAX_TOK
    assert max(sizes) >= build.MIN_TOK
    assert all(r[1] <= r[2] for r in md)
    assert all(r[5:8] == (None, None, None) for r in rows if r[0].endswith(".md"))
    assert md[0][1] == 1 and md[0][3].startswith("a > Intro")
    assert md[0][2] < md[-1][2]  # line ranges advance through the file
    assert con.execute("SELECT value FROM meta WHERE key = 'build_key'").fetchone() == (
        key,
    )

    hit = con.execute(
        "SELECT c.doc_path, c.heading_path FROM chunks_fts f JOIN chunks c"
        " ON c.chunk_id = f.rowid WHERE chunks_fts MATCH 'zebra'"
    ).fetchall()
    assert len(hit) == 1 and hit[0][0].endswith("/a.md")

    # table rows bind the header labels to the values and carry their address
    csv_rows = [r for r in rows if r[0].endswith("/t.csv")]
    assert len(csv_rows) == 1 and csv_rows[0][1:3] == (1, 2)
    assert csv_rows[0][5:8] == (None, 1, 2)
    assert "year: 2024 | value: 12345.678" in csv_rows[0][4]

    # a CJK term is findable mid-run, and separator/page-number text is not its
    # own chunk; no chunk is only punctuation
    cjk = con.execute(
        "SELECT c.text FROM chunks_fts f JOIN chunks c ON c.chunk_id = f.rowid"
        " WHERE chunks_fts MATCH ?",
        (f'cjk:"{build.cjk_split("储能")}"',),
    ).fetchall()
    assert len(cjk) == 1 and "动力电池储能" in cjk[0][0]
    assert all(any(ch.isalnum() for ch in r[4]) for r in rows)
    assert not any(r[4].strip() in {"---", "114"} for r in rows)

    # v5: canonical numbers, unicode61 main table, trigram table, vocabulary
    assert con.execute(
        "SELECT value FROM meta WHERE key = 'chunker_version'"
    ).fetchone() == ("5",)
    assert "numbers" in {r[1] for r in con.execute("PRAGMA table_info(chunks)")}
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master")}
    assert {"chunks_trigram", "chunks_vocab"} <= tables
    fts_sql = con.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'chunks_fts'"
    ).fetchone()[0]
    assert "tokenize='unicode61'" in fts_sql and "porter" not in fts_sql

    numbers = con.execute(
        "SELECT numbers FROM chunks WHERE doc_path LIKE ?", ("%/t.csv",)
    ).fetchone()[0]
    assert numbers == "2024 12345.678"
    numeric_hit = con.execute(
        "SELECT c.doc_path FROM chunks_fts f JOIN chunks c ON c.chunk_id = f.rowid"
        " WHERE chunks_fts MATCH ?",
        ('numbers:"2024"',),
    ).fetchall()
    assert len(numeric_hit) == 1 and numeric_hit[0][0].endswith("/t.csv")


def test_xlsx_chunks_carry_sheet_and_row(tmp_path):
    tokenizer = WordTokenizer()
    docs = tmp_path / "docs"
    root = docs / "Test Domain"
    root.mkdir(parents=True)
    path = _small_workbook(root / "t.xlsx")

    build.build_domain("Test Domain", docs, tmp_path / "index", tokenizer=tokenizer)
    con = sqlite3.connect(tmp_path / "index" / "test-domain.sqlite")
    try:
        rows = con.execute(
            "SELECT sheet, row, row_end, text FROM chunks WHERE doc_path LIKE ?",
            ("%/t.xlsx",),
        ).fetchall()
    finally:
        con.close()

    data = [r for r in rows if r[0] == "Data"]
    assert len(data) == 1
    assert data[0][1:3] == (1, 6)
    assert "Country: France | 2019: 1.2 | 2020: 1.3" in data[0][3]

    # The title and unit rows do not stop the search; row 5 binds the header line.
    rendered = {number: text for _, number, text in build.table_rows(path, "Data")}
    assert rendered[5] == "Country: France | 2019: 1.2 | 2020: 1.3"

    # A text row above numbers in other columns is not a header (MLIT case).
    blocks = next(r[3] for r in rows if r[0] == "Blocks")
    assert "A: Group | B: Label" in blocks
    assert "C: 3.5 | D: 4.5" in blocks
    notes = next(r[3] for r in rows if r[0] == "Notes")
    assert "A: " in notes

    # Two header lines merge top line first; an unlabeled column keeps its letter.
    assert build.header_labels(
        [("Average", 2012, 2013), ("1997-07", "Fourth quarter", None)]
    ) == ["Average 1997-07", "2012 Fourth quarter", "2013"]


def test_table_chunks_stay_inside_one_sheet(tmp_path):
    tokenizer = WordTokenizer()
    docs = tmp_path / "docs"
    root = docs / "Test Domain"
    root.mkdir(parents=True)
    path = _small_workbook(root / "t.xlsx")

    build.build_domain("Test Domain", docs, tmp_path / "index", tokenizer=tokenizer)
    con = sqlite3.connect(tmp_path / "index" / "test-domain.sqlite")
    try:
        rows = con.execute(
            "SELECT line_start, line_end, sheet, row, row_end, text FROM chunks"
            " WHERE doc_path LIKE ?",
            ("%/t.xlsx",),
        ).fetchall()
    finally:
        con.close()

    rendered: dict[str, set[str]] = {}
    for sheet, _, text in build.table_rows(path):
        rendered.setdefault(sheet, set()).add(text)

    assert {r[2] for r in rows} == {"Data", "Blocks", "Tiny", "Notes"}
    # Tiny is smaller than STRAY_TOK but still gets its own chunk.
    assert sum(1 for r in rows if r[2] == "Tiny") == 1
    for line_start, line_end, sheet, row, row_end, text in rows:
        assert line_start <= line_end and row <= row_end
        assert set(text.split("\n\n")) <= rendered[sheet]


def test_csv_multiline_cell_is_one_record(tmp_path):
    tokenizer = WordTokenizer()
    path = tmp_path / "t.csv"
    path.write_text(
        'year,note\n2024,"line one\nline two"\n2025,plain\n', encoding="utf-8"
    )

    units = list(build._csv_units(path))

    assert [unit.row for unit in units] == [1, 2, 3]
    assert units[1].line_start == units[1].line_end == 2
    # One number per record: the header rule keeps the column letters.
    assert units[1].text == "A: 2024 | B: line one line two"

    ch = build.chunks(units, tokenizer)
    assert len(ch) == 1 and ch[0].sheet is None
    assert (ch[0].row, ch[0].row_end) == (1, 3)


def test_fit_terminates_when_trailing_tokens_share_an_offset():
    tokenizer = ByteFallbackTokenizer()
    pieces = list(build._fit(build.Unit("Doc", 1, 1, "x" * 1000), tokenizer))

    assert pieces
    assert all(build.n_tokens(p.text, tokenizer) <= build.MAX_TOK for p in pieces)


def test_build_key_is_reproducible_and_tracks_the_corpus(tmp_path):
    tokenizer = WordTokenizer()
    docs = tmp_path / "docs"
    root = docs / "Test Domain"
    root.mkdir(parents=True)
    (root / "a.md").write_text("# Alpha\n\nalpha alpha\n", encoding="utf-8")

    _, _, _, first = build.build_domain(
        "Test Domain", docs, tmp_path / "one", tokenizer=tokenizer
    )
    _, _, _, second = build.build_domain(
        "Test Domain", docs, tmp_path / "two", tokenizer=tokenizer
    )
    assert first == second

    (root / "a.md").write_text("# Alpha\n\nalpha alpha changed\n", encoding="utf-8")
    _, _, _, changed = build.build_domain(
        "Test Domain", docs, tmp_path / "three", tokenizer=tokenizer
    )
    assert changed != first


def test_oversized_paragraph_is_split_then_packed():
    tokenizer = WordTokenizer()
    units = list(build._md_units("# Big\n\n" + "word " * 4000, "big"))
    ch = build.chunks(units, tokenizer)
    assert max(build.n_tokens(c.text, tokenizer) for c in ch) <= build.MAX_TOK
    assert (
        sum(c.text.count("word") for c in ch) >= 4000
    )  # overlap may repeat, nothing lost


def test_size_split_has_overlap_and_valid_lines():
    tokenizer = WordTokenizer()
    unit = build.Unit(
        "Doc", 1, 1, "\n".join(["alpha beta gamma delta epsilon zeta eta theta"] * 120)
    )
    pieces = list(build._fit(unit, tokenizer))

    assert len(pieces) > 1
    assert all(build.n_tokens(p.text, tokenizer) <= build.MAX_TOK for p in pieces)
    first_spans = tokenizer.spans(pieces[0].text)
    overlap = pieces[0].text[first_spans[-build.OVERLAP_TOK][0] :].strip()
    assert overlap and pieces[1].text.startswith(overlap)
    assert all(p.line_start <= p.line_end for p in pieces)
    assert pieces[1].line_start <= pieces[0].line_end  # the overlap keeps lines valid


def test_every_flush_starts_the_next_chunk_with_the_tail():
    tokenizer = WordTokenizer()
    units = [
        build.Unit(f"Doc > H{i}", i * 2 + 1, i * 2 + 2, "word " * 300) for i in range(4)
    ]
    ch = build.chunks(units, tokenizer)

    assert len(ch) > 1
    tail = ch[0].text.split()[-build.OVERLAP_TOK :]
    assert tail and ch[1].text.split()[: len(tail)] == tail
    assert ch[1].line_start <= ch[0].line_end


def test_long_breadcrumb_keeps_the_deepest_section():
    capped = build.breadcrumb("Doc", "x" * 500, "Deepest")

    assert len(capped) == build.BREADCRUMB_CHARS
    assert capped.endswith("Deepest")
    assert build.breadcrumb("Doc", "Section") == "Doc > Section"


@pytest.mark.skipif(not TOKENIZER.is_file(), reason="embedder tokenizer not installed")
def test_dense_numeric_table_is_split_by_real_tokens():
    tokenizer = build.EmbeddingGemmaTokenizer()
    dense = " | ".join(f"{i}.{i * 7 % 100:02d}" for i in range(1, 351))

    # The old 4-chars estimate would have kept this whole.
    assert len(dense) // 4 <= build.MAX_TOK
    assert build.n_tokens(dense, tokenizer) > build.EMBED_MAX_TOKENS

    pieces = list(build._fit(build.Unit("Table", 1, 1, dense), tokenizer))
    assert len(pieces) > 1
    assert all(build.n_tokens(p.text, tokenizer) <= build.MAX_TOK for p in pieces)

    # A capped breadcrumb plus a full chunk still fits the window.
    title = build.breadcrumb("Doc", "x" * 500, "Table")
    ch = build.chunks([build.Unit(title, 1, 1, dense)], tokenizer)
    assert all(
        build.n_tokens(build.document_text(c.heading_path, c.text), tokenizer)
        <= build.EMBED_MAX_TOKENS
        for c in ch
    )


def test_build_rejects_a_chunk_over_the_embedder_window(tmp_path, monkeypatch):
    tokenizer = WordTokenizer()
    monkeypatch.setattr(build, "MAX_TOK", 2000)  # let the packer keep a wide chunk
    docs = tmp_path / "docs"
    root = docs / "Test Domain"
    root.mkdir(parents=True)
    (root / "a.md").write_text("# Big\n\n" + "word " * 1500, encoding="utf-8")

    with pytest.raises(ValueError, match="embedder window"):
        build.build_domain("Test Domain", docs, tmp_path / "index", tokenizer=tokenizer)
    assert not (tmp_path / "index" / "test-domain.sqlite").exists()


def test_embedded_domain_tables_and_knn(tmp_path):
    pytest.importorskip("sqlite_vec")
    docs = tmp_path / "docs"
    root = docs / "Test Domain"
    root.mkdir(parents=True)
    (root / "a.md").write_text("# Alpha\n\nalpha alpha\n", encoding="utf-8")
    (root / "b.md").write_text("# Zebra\n\nzebra zebra\n", encoding="utf-8")

    counts, n_chunks, db, _ = build.build_domain(
        "Test Domain",
        docs,
        tmp_path / "index",
        FakeEmbedder(),
        tokenizer=WordTokenizer(),
    )

    assert counts == {"md": 2, "xlsx": 0, "csv": 0} and n_chunks == 2
    con = sqlite3.connect(db)
    try:
        # The FTS5 path still works without the extension; only vec0 needs it.
        assert con.execute("SELECT count(*) FROM chunks").fetchone()[0] == 2
        build.load_vec(con)
        assert con.execute("SELECT count(*) FROM chunk_vectors").fetchone()[0] == 2
        hits = search.dense_chunks(con, FakeEmbedder.vector("zebra"), k=2)
        assert hits and hits[0][1].endswith("/b.md")
        fused = search.reciprocal_rank_fusion(
            [search.bm25_chunks(con, "zebra", 2), hits], k=2
        )
        assert fused and fused[0][1].endswith("/b.md")

        # RRF alone ties, and chunk id puts a.md first; a cross-encoder that
        # prefers zebra must reverse that and still cap at k.
        class PreferZebra:
            def __init__(self):
                self.documents = []

            def score(self, query, documents):
                self.documents.append(list(documents))
                return [1.0 if "zebra" in text else 0.0 for text in documents]

        plain = search.hybrid_chunks(con, "alpha", FakeEmbedder.vector("zebra"), k=2)
        assert plain[0][1].endswith("/a.md")

        cross = PreferZebra()
        reranked = search.hybrid_chunks(
            con, "alpha", FakeEmbedder.vector("zebra"), k=1, reranker=cross
        )
        assert len(reranked) == 1 and reranked[0][1].endswith("/b.md")
        assert any("zebra" in text for text in cross.documents[0])

        class Tied:
            def score(self, query, documents):
                return [1.0] * len(documents)

        assert (
            search.hybrid_chunks(
                con, "alpha", FakeEmbedder.vector("zebra"), k=2, reranker=Tied()
            )
            == plain
        )
    finally:
        con.close()


def test_rrf_weights_lean_the_fusion_toward_one_ranker():
    bm25 = [(2, "b.md", 1, 2), (1, "a.md", 1, 2)]
    dense = [(1, "a.md", 1, 2), (2, "b.md", 1, 2)]

    def order(weights):
        return [
            hit[0]
            for hit in search.reciprocal_rank_fusion(
                [bm25, dense], k=2, weights=weights
            )
        ]

    assert order(None) == order((1.0, 1.0)) == [1, 2]
    assert order((2.0, 1.0)) == [2, 1]
    assert order((1.0, 2.0)) == [1, 2]


def test_rrf_weights_reject_bad_shapes():
    ranking = [(1, "a.md", 1, 2)]
    for weights in (
        (1.0,),
        (-1.0, 1.0),
        (1.0, float("inf")),
        (1.0, float("nan")),
        (0.0, 0.0),
    ):
        with pytest.raises(ValueError):
            search.reciprocal_rank_fusion([ranking, ranking], k=1, weights=weights)
    assert search.reciprocal_rank_fusion([], k=1) == []


def test_build_resumes_from_a_committed_tmp(tmp_path):
    pytest.importorskip("sqlite_vec")
    tokenizer = WordTokenizer()
    docs = tmp_path / "docs"
    root = docs / "Test Domain"
    root.mkdir(parents=True)
    (root / "a.md").write_text("# Alpha\n\nalpha alpha\n", encoding="utf-8")
    (root / "b.md").write_text("# Zebra\n\nzebra zebra\n", encoding="utf-8")
    index = tmp_path / "index"

    _, total, db, key = build.build_domain(
        "Test Domain", docs, index, FakeEmbedder(), tokenizer=tokenizer
    )
    assert total == 2

    # Simulate a crash after a.md: the tmp has a committed file and b.md is
    # missing. The next run must skip a.md and finish b.md.
    tmp = index / "test-domain.sqlite.tmp"
    shutil.copy2(db, tmp)
    con = sqlite3.connect(tmp)
    build.load_vec(con)
    ids = [
        row[0]
        for row in con.execute(
            "SELECT chunk_id FROM chunks WHERE doc_path LIKE ?", ("%/b.md",)
        )
    ]
    for chunk_id in ids:
        con.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,))
    con.execute("DELETE FROM chunks WHERE doc_path LIKE ?", ("%/b.md",))
    con.commit()
    con.close()

    _, total, db, resumed_key = build.build_domain(
        "Test Domain", docs, index, FakeEmbedder(), tokenizer=tokenizer
    )
    assert resumed_key == key and total == 2

    con = sqlite3.connect(db)
    try:
        docs_in_db = {
            row[0] for row in con.execute("SELECT DISTINCT doc_path FROM chunks")
        }
        build.load_vec(con)
        chunks = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
        vectors = con.execute("SELECT count(*) FROM chunk_vectors").fetchone()[0]
    finally:
        con.close()
    assert len(docs_in_db) == 2
    assert vectors == chunks

    # A resumed build must repopulate the trigram table even when the crash
    # left it empty: the final rebuild runs on every pass.
    tmp = index / "test-domain.sqlite.tmp"
    shutil.copy2(db, tmp)
    con = sqlite3.connect(tmp)
    con.execute("INSERT INTO chunks_trigram(chunks_trigram) VALUES ('delete-all')")
    con.execute(
        "INSERT INTO chunks (chunk_id, domain, doc_path, line_start, line_end,"
        " heading_path, text, cjk, numbers, sheet, row, row_end)"
        " VALUES (999, 'Test Domain', 'sentinel.md', 1, 1, 'Sentinel',"
        " 'sentinel', '', '', NULL, NULL, NULL)"
    )
    con.commit()
    con.close()

    _, total, db, resumed_key = build.build_domain(
        "Test Domain", docs, index, FakeEmbedder(), tokenizer=tokenizer
    )
    assert resumed_key == key and total == 3
    con = sqlite3.connect(db)
    try:
        assert (
            con.execute(
                "SELECT count(*) FROM chunks WHERE doc_path = 'sentinel.md'"
            ).fetchone()[0]
            == 1
        )
        trigram_hits = con.execute(
            "SELECT c.doc_path FROM chunks_trigram t JOIN chunks c"
            " ON c.chunk_id = t.rowid WHERE chunks_trigram MATCH ?",
            ('text:"zebra"',),
        ).fetchall()
    finally:
        con.close()
    assert len(trigram_hits) == 1 and trigram_hits[0][0].endswith("/b.md")


def test_exact_number_outranks_digit_only_chunks(tmp_path):
    con, _ = _built(
        tmp_path,
        {
            "exact.md": "The reading values are 1,234.5 kWh.",
            "digits.md": "The reading values are 1,234 and 5 kWh.",
            "single.md": "The reading values are 1 and 234 and 5 kWh.",
        },
    )
    try:
        for query in ("1,234.5", "1.234,5", "values 1,234.5"):
            hits = search.bm25_chunks(con, query)
            assert [Path(hit[1]).name for hit in hits] == ["exact.md"]
        terms, _ = search.query_terms("1,234.5")
        assert search.trigram_expression(terms, {}) == 'numbers:"1234.5"'
    finally:
        con.close()


def test_german_compound_and_decimal_match(tmp_path):
    con, _ = _built(
        tmp_path,
        {
            "de.md": "Der Batteriespeicher speichert 477,7 TWh.",
            "other.md": "A grid battery stores 12.5 TWh.",
        },
    )
    try:
        hits = search.bm25_chunks(con, "Batteriespeicher")
        assert hits and Path(hits[0][1]).name == "de.md"

        for query in ("477,7", "477.7"):
            hits = search.bm25_chunks(con, query)
            assert [Path(hit[1]).name for hit in hits] == ["de.md"]
    finally:
        con.close()


def test_trigram_matches_a_substring_inside_a_compound(tmp_path):
    con, _ = _built(
        tmp_path,
        {
            "de.md": "Der Batteriespeicher speichert 477,7 TWh.",
            "other.md": "A grid battery stores 12.5 TWh.",
        },
    )
    try:
        assert (
            con.execute(
                "SELECT count(*) FROM chunks_vocab WHERE term = 'speicher'"
            ).fetchone()[0]
            == 0
        )

        terms, cjk = search.query_terms("Speicher")
        df = search.document_frequencies(
            con, [term.text for term in terms if term.number is None]
        )
        assert df.get("speicher", 0) == 0
        main = search.bounded_expression(terms, cjk, df)
        assert (
            con.execute(
                "SELECT c.doc_path FROM chunks_fts f JOIN chunks c ON c.chunk_id = f.rowid"
                " WHERE chunks_fts MATCH ?",
                (main,),
            ).fetchall()
            == []
        )
        assert search.trigram_expression(terms, df) == '(text:"speicher")'

        hits = search.bm25_chunks(con, "Speicher")
        assert [Path(hit[1]).name for hit in hits] == ["de.md"]
    finally:
        con.close()


def test_trigram_requires_every_long_number(tmp_path):
    con, _ = _built(
        tmp_path,
        {
            "both.md": "The readings are 1,234.5 and 6,789.0.",
            "first.md": "The reading is 1,234.5.",
            "second.md": "The reading is 6,789.0.",
        },
    )
    try:
        terms, _ = search.query_terms("1,234.5 6,789.0")
        df = search.document_frequencies(
            con, [term.text for term in terms if term.number is None]
        )
        assert search.trigram_expression(terms, df) == (
            'numbers:"1234.5" AND numbers:"6789"'
        )

        direct = con.execute(
            "SELECT c.doc_path FROM chunks_trigram t JOIN chunks c"
            " ON c.chunk_id = t.rowid WHERE chunks_trigram MATCH ?",
            ('numbers:"1234.5" OR numbers:"6789"',),
        ).fetchall()
        assert len(direct) == 3

        hits = search.bm25_chunks(con, "1,234.5 6,789.0", 50)
        assert [Path(hit[1]).name for hit in hits] == ["both.md"]
    finally:
        con.close()


def test_trigram_requires_a_df_zero_word_with_a_number(tmp_path):
    con, _ = _built(
        tmp_path,
        {
            "mixed.md": "Der Batteriespeicher speichert 1,234.5 TWh.",
            "number-only.md": "The store holds 1,234.5 TWh.",
        },
    )
    try:
        terms, _ = search.query_terms("Speicher 1,234.5")
        df = search.document_frequencies(
            con, [term.text for term in terms if term.number is None]
        )
        assert search.trigram_expression(terms, df) == (
            'numbers:"1234.5" AND (text:"speicher")'
        )

        hits = search.bm25_chunks(con, "Speicher 1,234.5", 50)
        assert [Path(hit[1]).name for hit in hits] == ["mixed.md"]
    finally:
        con.close()


def test_long_query_with_a_df_zero_term_reaches_the_trigram(tmp_path):
    con, _ = _built(
        tmp_path,
        {
            "common.md": "market growth total",
            "compound.md": "Der Batteriespeicher speichert Strom.",
        },
    )
    query = "market growth total Speicher"
    try:
        terms, cjk = search.query_terms(query)
        df = search.document_frequencies(
            con, [term.text for term in terms if term.number is None]
        )
        assert df.get("speicher", 0) == 0
        assert search.bounded_expression(terms, cjk, df) == (
            '"market" AND ("growth" OR "total")'
        )
        assert search.rescue_terms(terms, df) == ["speicher"]
        assert search.trigram_expression(terms, df) == '(text:"speicher")'

        hits = search.bm25_chunks(con, query, 50)
        assert "compound.md" in [Path(hit[1]).name for hit in hits]
    finally:
        con.close()


def test_cjk_with_a_df_zero_term_keeps_both(tmp_path):
    con, _ = _built(
        tmp_path,
        {
            "latin.md": "market growth total",
            "cjk.md": "动力电池储能出货高增",
            "compound.md": "Der Batteriespeicher speichert Strom.",
        },
    )
    query = "market growth total Speicher 储能"
    try:
        names = [Path(hit[1]).name for hit in search.bm25_chunks(con, query, 50)]
        assert {"cjk.md", "compound.md"} <= set(names)
    finally:
        con.close()


def test_short_number_is_required_across_a_cjk_or(tmp_path):
    con, _ = _built(
        tmp_path,
        {
            "five.md": "market growth total 5",
            "cjk-five.md": "market growth total 5 动力电池储能",
            "cjk.md": "动力电池储能",
        },
    )
    query = "market growth total 5 储能"
    try:
        names = [Path(hit[1]).name for hit in search.bm25_chunks(con, query, 50)]
        assert "cjk.md" not in names
        assert {"five.md", "cjk-five.md"} <= set(names)
    finally:
        con.close()


def test_short_number_is_required_in_the_trigram_rescue(tmp_path):
    con, _ = _built(
        tmp_path,
        {
            "with-five.md": "Der Batteriespeicher speichert 5 TWh.",
            "without-five.md": "Der Batteriespeicher speichert Strom.",
        },
    )
    query = "Speicher 5"
    try:
        terms, cjk = search.query_terms(query)
        df = search.document_frequencies(
            con, [term.text for term in terms if term.number is None]
        )
        assert search.bounded_expression(terms, cjk, df) == (
            'numbers:"5" AND "speicher"'
        )
        assert search.rescue_terms(terms, df) == ["speicher"]
        assert search.short_number_filters(terms) == ['numbers:"5"']

        names = [Path(hit[1]).name for hit in search.bm25_chunks(con, query, 50)]
        assert names == ["with-five.md"]
    finally:
        con.close()


def test_three_missing_words_reach_the_trigram(tmp_path):
    con, _ = _built(
        tmp_path,
        {
            "common.md": "market growth total",
            "rare.md": "argonit data",
        },
    )
    query = "market growth total krypton xenon argon"
    try:
        terms, cjk = search.query_terms(query)
        df = search.document_frequencies(
            con, [term.text for term in terms if term.number is None]
        )
        assert search.rescue_terms(terms, df) == ["krypton", "xenon", "argon"]
        assert search.trigram_expression(terms, df) == (
            '(text:"krypton" OR text:"xenon" OR text:"argon")'
        )

        names = [Path(hit[1]).name for hit in search.bm25_chunks(con, query, 50)]
        assert "rare.md" in names
    finally:
        con.close()


def test_bounded_expression_caps_the_rescue_group():
    words = [f"missing{index:02d}" for index in range(1, 41)]
    terms, _ = search.query_terms(" ".join(words))

    rescue = search.rescue_terms(terms, {})
    assert len(rescue) == search.MAX_RESCUE_TERMS == 32
    assert len(re.findall(r'text:"', search.trigram_expression(terms, {}))) == 32


def test_merge_helpers_return_nothing_for_zero_k():
    hit = (1, "a.md", 1, 2)
    assert search._merge_hits([hit], [hit], 0) == []
    assert search._rescue_merge([hit], [hit], 0) == []


def test_cjk_and_df_zero_rescue_survive_a_filled_k(tmp_path):
    files = {f"common-{index:02d}.md": "market growth total" for index in range(1, 21)}
    files["cjk.md"] = "动力电池储能出货高增"
    files["compound.md"] = "Der Batteriespeicher speichert Strom."
    con, _ = _built(tmp_path, files)
    query = "market growth total Speicher 储能"
    try:
        names = [Path(hit[1]).name for hit in search.bm25_chunks(con, query, 10)]
        assert "cjk.md" in names
        assert "compound.md" in names
    finally:
        con.close()


def test_three_missing_words_survive_a_filled_k(tmp_path):
    files = {f"common-{index:02d}.md": "market growth total" for index in range(1, 21)}
    files["rare.md"] = "argonit data"
    con, _ = _built(tmp_path, files)
    query = "market growth total krypton xenon argon"
    try:
        names = [Path(hit[1]).name for hit in search.bm25_chunks(con, query, 10)]
        assert "rare.md" in names
    finally:
        con.close()


def test_mixed_cjk_query_keeps_cjk_only_chunks(tmp_path):
    con, _ = _built(
        tmp_path,
        {
            "latin.md": "market growth total",
            "cjk.md": "动力电池储能出货高增",
        },
    )
    query = "market growth total 储能"
    try:
        terms, cjk = search.query_terms(query)
        df = search.document_frequencies(
            con, [term.text for term in terms if term.number is None]
        )
        assert search.bounded_expression(terms, cjk, df) == (
            '("market" AND ("growth" OR "total")) OR cjk:"储 能"'
        )

        names = [Path(hit[1]).name for hit in search.bm25_chunks(con, query, 50)]
        assert {"latin.md", "cjk.md"} <= set(names)
    finally:
        con.close()


def test_bm25_works_on_a_read_only_connection(tmp_path):
    con, db = _built(tmp_path, {"a.md": "alpha alpha", "b.md": "Der Batteriespeicher"})
    con.close()
    ro = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        hits = search.bm25_chunks(ro, "Speicher", 5)
        assert [Path(hit[1]).name for hit in hits] == ["b.md"]
    finally:
        ro.close()


def test_long_question_requires_the_rarest_term(tmp_path):
    files = {"rare.md": "krypton market growth isotope ratio"}
    files.update(
        {
            f"common-{index:02d}.md": "market growth total percent value"
            for index in range(1, 21)
        }
    )
    con, _ = _built(tmp_path, files)
    query = "what is the market growth total percent value krypton"
    try:
        hits = search.bm25_chunks(con, query, 50)
        assert [Path(hit[1]).name for hit in hits] == ["rare.md"]

        legacy = con.execute(
            "SELECT c.doc_path FROM chunks_fts f JOIN chunks c"
            " ON c.chunk_id = f.rowid WHERE chunks_fts MATCH ? LIMIT 50",
            (search.match_expression(query),),
        ).fetchall()
        assert any(Path(row[0]).name.startswith("common-") for row in legacy)
    finally:
        con.close()


def test_bounded_query_falls_back_to_the_legacy_or(tmp_path):
    con, _ = _built(tmp_path, {"a.md": "market alpha", "b.md": "growth total beta"})
    query = "market growth total"
    try:
        terms, cjk = search.query_terms(query)
        df = search.document_frequencies(
            con, [term.text for term in terms if term.number is None]
        )
        expression = search.bounded_expression(terms, cjk, df)
        assert expression == '"market" AND ("growth" OR "total")'
        assert search.trigram_expression(terms, df) == ""
        assert (
            con.execute(
                "SELECT c.doc_path FROM chunks_fts f JOIN chunks c ON c.chunk_id = f.rowid"
                " WHERE chunks_fts MATCH ?",
                (expression,),
            ).fetchall()
            == []
        )

        hits = search.bm25_chunks(con, query, 50)
        assert {Path(hit[1]).name for hit in hits} == {"a.md", "b.md"}
    finally:
        con.close()


def test_bounded_expression_keeps_or_for_short_queries():
    terms, cjk = search.query_terms("alpha beta")
    assert search.bounded_expression(terms, cjk, {}) == '("alpha" OR "beta")'

    terms, cjk = search.query_terms("total 4.2 percent")
    assert search.numeric_filters(terms) == ['numbers:"4.2"']
    assert search.bounded_expression(terms, cjk, {"total": 10, "percent": 5}) == (
        '("total" OR "percent")'
    )
    assert search.trigram_expression(terms, {"total": 10, "percent": 5}) == (
        'numbers:"4.2"'
    )

    terms, cjk = search.query_terms("market 5")
    assert search.bounded_expression(terms, cjk, {"market": 10}) == (
        'numbers:"5" AND "market"'
    )


def test_bounded_expression_caps_the_or_tail():
    words = [f"word{index:02d}" for index in range(1, 41)]
    terms, cjk = search.query_terms(" ".join(words))
    df = {word: index for index, word in enumerate(words, 1)}

    expression = search.bounded_expression(terms, cjk, df)
    quoted = re.findall(r'"([^"]+)"', expression)
    assert len(quoted) == search.MAX_MATCH_TERMS
    assert quoted[0] == "word01"


@pytest.mark.parametrize("state", ["no_meta", "version_4", "no_trigram"])
def test_bm25_rejects_a_pre_v5_index(state):
    con = sqlite3.connect(":memory:")
    con.executescript(build.SCHEMA)
    if state == "version_4":
        con.execute("INSERT INTO meta (key, value) VALUES ('chunker_version', '4')")
    elif state == "no_trigram":
        con.execute("INSERT INTO meta (key, value) VALUES ('chunker_version', '5')")
        con.execute("DROP TABLE chunks_trigram")
    try:
        with pytest.raises(RuntimeError, match=r"chunker v5.*build\.py --embed"):
            search.bm25_chunks(con, "x")
    finally:
        con.close()


def test_timing_disabled_by_default_records_nothing(tmp_path, monkeypatch):
    pytest.importorskip("sqlite_vec")
    monkeypatch.delenv("AGORA_TIMING", raising=False)
    timing.reset()
    docs = tmp_path / "docs"
    root = docs / "Test Domain"
    root.mkdir(parents=True)
    (root / "a.md").write_text("# Alpha\n\nalpha alpha\n", encoding="utf-8")
    (root / "b.md").write_text("# Zebra\n\nzebra zebra\n", encoding="utf-8")
    _, _, db, _ = build.build_domain(
        "Test Domain",
        docs,
        tmp_path / "index",
        FakeEmbedder(),
        tokenizer=WordTokenizer(),
    )

    class PreferZebra:
        def score(self, query, documents):
            return [1.0 if "zebra" in text else 0.0 for text in documents]

    con = sqlite3.connect(db)
    try:
        vector = FakeEmbedder.vector("zebra")
        plain = search.hybrid_chunks(con, "alpha", vector, k=2)
        reranked = search.hybrid_chunks(
            con, "alpha", vector, k=1, reranker=PreferZebra()
        )
        assert plain and plain[0][1].endswith("/a.md")
        assert reranked and reranked[0][1].endswith("/b.md")
        assert timing.stats() == {}
    finally:
        con.close()


def test_timing_records_retrieval_stages_and_reset(tmp_path, monkeypatch):
    pytest.importorskip("sqlite_vec")
    monkeypatch.setenv("AGORA_TIMING", "1")
    search.reset_retrieval_stats()
    docs = tmp_path / "docs"
    root = docs / "Test Domain"
    root.mkdir(parents=True)
    (root / "a.md").write_text("# Alpha\n\nalpha alpha\n", encoding="utf-8")
    (root / "b.md").write_text("# Zebra\n\nzebra zebra\n", encoding="utf-8")
    _, _, db, _ = build.build_domain(
        "Test Domain",
        docs,
        tmp_path / "index",
        FakeEmbedder(),
        tokenizer=WordTokenizer(),
    )

    class FakeModel:
        def encode_queries(self, texts):
            return np.stack([FakeEmbedder.vector(text) for text in texts])

    class FakeReranker(rerank.VllmReranker):
        def _score_batch(self, query, documents):
            return [1.0 if "zebra" in text else 0.0 for text in documents]

    monkeypatch.setattr(embed, "_MODEL", FakeModel())
    con = sqlite3.connect(db)
    try:
        hits = search.hybrid_search_ranked(con, "alpha", k=1, reranker=FakeReranker())
        assert hits and hits[0][0].endswith("/b.md")
        stats = timing.stats()
        for key in ("embed_s", "bm25_s", "dense_s", "rerank_s"):
            assert key in stats
            assert stats[key] >= 0.0
        assert search.timing_stats() == stats

        search.reset_retrieval_stats()
        assert timing.stats() == {}
        assert search.timing_stats() == {}
    finally:
        con.close()


def test_nan_embedding_aborts_build_and_leaves_no_database(tmp_path):
    pytest.importorskip("sqlite_vec")
    docs = tmp_path / "docs"
    root = docs / "Test Domain"
    root.mkdir(parents=True)
    (root / "a.md").write_text("# Alpha\n\nalpha alpha\n", encoding="utf-8")
    index_dir = tmp_path / "index"

    # Deliberate trigger of the NaN landmine from PLAN §5.1: the build must
    # fail before the vector reaches sqlite-vec, and must not leave a db behind.
    with pytest.raises(ValueError, match="non-finite"):
        build.build_domain(
            "Test Domain", docs, index_dir, NanEmbedder(), tokenizer=WordTokenizer()
        )
    assert not (index_dir / "test-domain.sqlite").exists()
    assert not (index_dir / "test-domain.sqlite.tmp").exists()
