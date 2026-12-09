"""Issue #20: search_docs honours a requested depth up to policy.MAX_K."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

import openpyxl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "domains" / "agora"))

import harness.graph as graph  # noqa: E402
import harness.policy as policy  # noqa: E402
import harness.tools as tools  # noqa: E402


OLD_SCHEMA = """
CREATE TABLE chunks (
    chunk_id INTEGER PRIMARY KEY,
    domain TEXT NOT NULL,
    doc_path TEXT NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    heading_path TEXT NOT NULL,
    text TEXT NOT NULL,
    cjk TEXT NOT NULL
);
"""


def _context(tmp_path: Path, rows: int = 10) -> tools.Context:
    """A tiny real index: search_docs rereads each hit from the chunks table."""
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    con = sqlite3.connect(index_dir / "test-domain.sqlite")
    con.executescript(tools.index_search.build.SCHEMA)
    for index in range(1, rows + 1):
        con.execute(
            "INSERT INTO chunks (chunk_id, domain, doc_path, line_start,"
            " line_end, heading_path, text, cjk, numbers, sheet, row, row_end)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)",
            (
                index,
                "Test Domain",
                f"doc{index}.md",
                index,
                index,
                f"Heading {index}",
                f"snippet {index}",
                "",
                "",
            ),
        )
    con.commit()
    con.close()
    return tools.Context(domain="Test Domain", data_dir=tmp_path, index_dir=index_dir)


def _legacy_context(tmp_path: Path) -> tools.Context:
    """An index built before issue #29: no sheet, row or row_end columns."""
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    con = sqlite3.connect(index_dir / "test-domain.sqlite")
    con.executescript(OLD_SCHEMA)
    con.execute(
        "INSERT INTO chunks (chunk_id, domain, doc_path, line_start, line_end,"
        " heading_path, text, cjk) VALUES (1, 'Test Domain', 'doc1.md', 1, 1,"
        " 'Heading 1', 'snippet 1', '')"
    )
    con.commit()
    con.close()
    return tools.Context(domain="Test Domain", data_dir=tmp_path, index_dir=index_dir)


def _workbook(path: Path) -> Path:
    """The Data sheet of the issue #29 fixture: a title, a unit, two header lines."""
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
    wb.save(path)
    return path


def _table_context(tmp_path: Path) -> tools.Context:
    """A domain directory with one workbook and one multiline csv file."""
    docs = tmp_path / "documents" / "Test Domain"
    docs.mkdir(parents=True)
    _workbook(docs / "t.xlsx")
    (docs / "t.csv").write_text(
        'year,note\n2024,"line one\nline two"\n2025,plain\n', encoding="utf-8"
    )
    return tools.Context(
        domain="Test Domain", data_dir=tmp_path, index_dir=tmp_path / "index"
    )


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    """Real chunks table plus a fake ranked search that returns its first k."""
    ctx = _context(tmp_path)

    def fake_hybrid(con, query, k, **kwargs):
        rows = con.execute(
            "SELECT doc_path, line_start, line_end FROM chunks"
            " ORDER BY chunk_id LIMIT ?",
            (k,),
        ).fetchall()
        return [(*row, None) for row in rows]

    monkeypatch.setattr(tools.index_search, "hybrid_search_ranked", fake_hybrid)
    return ctx


def _hits(output: str) -> int:
    return len(re.findall(r"^\[\d+\] ", output, re.MULTILINE))


def test_search_docs_returns_the_requested_depth(indexed):
    assert _hits(tools.search_docs("q", k=10, ctx=indexed)) == 10


def test_omitted_k_uses_the_default(indexed, monkeypatch):
    seen: list[int] = []

    def fake_hybrid(con, query, k, **kwargs):
        seen.append(k)
        return []

    monkeypatch.setattr(tools.index_search, "hybrid_search_ranked", fake_hybrid)
    assert tools.search_docs("q", ctx=indexed) == "(no hits)"
    assert seen == [policy.K]


@pytest.mark.parametrize("requested, effective", [(99, policy.MAX_K), (0, 1), (-3, 1)])
def test_k_is_clamped(indexed, monkeypatch, requested, effective):
    seen: list[int] = []

    def fake_hybrid(con, query, k, **kwargs):
        seen.append(k)
        return []

    monkeypatch.setattr(tools.index_search, "hybrid_search_ranked", fake_hybrid)
    tools.search_docs("q", k=requested, ctx=indexed)
    assert seen == [effective]


def test_missing_index_names_the_build_command(tmp_path):
    ctx = tools.Context(
        domain="Test Domain", data_dir=tmp_path, index_dir=tmp_path / "missing"
    )
    with pytest.raises(FileNotFoundError, match="run index/build.py"):
        tools.search_docs("q", ctx=ctx)


def test_graph_passes_the_requested_depth_to_search_docs(indexed):
    def call(name, args, call_id):
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        }

    replies = iter(
        [
            call("search_docs", {"query": "q", "k": 10}, "c1"),
            call("answer", {"value": "done"}, "c2"),
        ]
    )

    def client(messages, specs, force=None):
        return dict(next(replies))

    state = graph.run("q", client, indexed)
    result = next(
        message["content"] for message in state["messages"] if message["role"] == "tool"
    )
    assert result.startswith("[1] ")
    assert "\n\n[10] " in result
    assert state["answer"] == "done"


def test_search_docs_labels_the_rerank_confidence(indexed, monkeypatch):
    def fake_hybrid(con, query, k, **kwargs):
        return [("doc1.md", 1, 1, 0.9), ("doc2.md", 2, 2, 0.1)]

    monkeypatch.setattr(tools.index_search, "hybrid_search_ranked", fake_hybrid)
    output = tools.search_docs("q", k=2, ctx=indexed)
    assert "[1] high doc1.md:1-1" in output
    assert "[2] low doc2.md:2-2" in output


def test_search_output_stays_within_the_snippet_budget(indexed, monkeypatch):
    con = sqlite3.connect(indexed.index_dir / "test-domain.sqlite")
    try:
        con.execute(
            "UPDATE chunks SET heading_path = ?, text = ? WHERE chunk_id = 1",
            ("H" * 200, "x" * (10 * policy.SNIPPET_CHARS)),
        )
        con.commit()
    finally:
        con.close()

    def fake_hybrid(con, query, k, **kwargs):
        return [("doc1.md", 1, 1, 0.9)] * k

    monkeypatch.setattr(tools.index_search, "hybrid_search_ranked", fake_hybrid)
    output = tools.search_docs("q", k=policy.K, ctx=indexed)
    assert output.count(" ...") == policy.K
    assert len(output) < policy.K * (policy.SNIPPET_CHARS + 512)


def test_search_spec_states_the_default_and_maximum():
    spec = next(
        item for item in tools.SPECS if item["function"]["name"] == "search_docs"
    )
    prop = spec["function"]["parameters"]["properties"]["k"]
    assert prop["minimum"] == 1
    assert prop["maximum"] == policy.MAX_K
    assert str(policy.K) in prop["description"]
    assert str(policy.MAX_K) in prop["description"]


def test_search_spec_describes_diversity_and_confidence():
    spec = next(
        item for item in tools.SPECS if item["function"]["name"] == "search_docs"
    )
    description = spec["function"]["description"].lower()
    assert "two chunks per document" in description
    assert "high/low" in description


def test_search_docs_cites_sheet_and_row(tmp_path, monkeypatch):
    ctx = _context(tmp_path, rows=0)
    con = sqlite3.connect(ctx.index_dir / "test-domain.sqlite")
    try:
        con.executemany(
            "INSERT INTO chunks (chunk_id, domain, doc_path, line_start,"
            " line_end, heading_path, text, cjk, numbers, sheet, row, row_end)"
            " VALUES (?, 'Test Domain', ?, ?, ?, ?, ?, '', '', ?, ?, ?)",
            [
                (
                    1,
                    "documents/Test Domain/t.xlsx",
                    1,
                    2,
                    "t > Data",
                    "Country: France | 2019 First quarter: 1.2",
                    "Data",
                    5,
                    6,
                ),
                (
                    2,
                    "documents/Test Domain/t.csv",
                    2,
                    2,
                    "t",
                    "A: 2024 | B: line one line two",
                    None,
                    2,
                    2,
                ),
            ],
        )
        con.commit()
    finally:
        con.close()

    def fake_hybrid(con, query, k, **kwargs):
        return [
            ("documents/Test Domain/t.xlsx", 1, 2, None),
            ("documents/Test Domain/t.csv", 2, 2, None),
        ]

    monkeypatch.setattr(tools.index_search, "hybrid_search_ranked", fake_hybrid)
    output = tools.search_docs("q", k=2, ctx=ctx)
    assert "[1] documents/Test Domain/t.xlsx!Data:5-6" in output
    assert "[2] documents/Test Domain/t.csv#2-2" in output


def test_search_docs_keeps_line_citations_without_address_columns(
    tmp_path, monkeypatch
):
    ctx = _legacy_context(tmp_path)

    def fake_hybrid(con, query, k, **kwargs):
        return [("doc1.md", 1, 1, None)]

    monkeypatch.setattr(tools.index_search, "hybrid_search_ranked", fake_hybrid)
    output = tools.search_docs("q", k=1, ctx=ctx)
    assert "[1] doc1.md:1-1" in output


def test_read_table_reads_the_cited_row(tmp_path):
    ctx = _table_context(tmp_path)
    workbook = ctx.docs_dir / "t.xlsx"
    rendered = {
        number: text
        for _, number, text in tools.index_build.table_rows(workbook, "Data")
    }

    assert tools.read_table("t.xlsx", 5, sheet="Data", ctx=ctx) == (
        f"t.xlsx!Data:5: {rendered[5]}"
    )
    assert "Country: France" in rendered[5]
    assert "2019: 1.2" in rendered[5]

    both = tools.read_table("t.xlsx", 5, sheet="Data", end=6, ctx=ctx)
    assert both.splitlines() == [
        f"t.xlsx!Data:5: {rendered[5]}",
        f"t.xlsx!Data:6: {rendered[6]}",
    ]

    record = tools.read_table("t.csv", 2, ctx=ctx)
    assert record.startswith("t.csv#2: ")
    assert "line one line two" in record
    assert "line one\nline two" not in record


def test_read_table_rejects_bad_addresses(tmp_path):
    ctx = _table_context(tmp_path)
    (ctx.docs_dir / "doc.md").write_text("plain text\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no sheet 'Missing'"):
        tools.read_table("t.xlsx", 5, sheet="Missing", ctx=ctx)
    with pytest.raises(ValueError, match="not a table"):
        tools.read_table("doc.md", 1, ctx=ctx)
    with pytest.raises(ValueError, match="must be omitted for a csv"):
        tools.read_table("t.csv", 2, sheet="Data", ctx=ctx)
    with pytest.raises(ValueError, match="sheet is required for an xlsx"):
        tools.read_table("t.xlsx", 5, ctx=ctx)
    assert tools.read_table("t.xlsx", 99, sheet="Data", ctx=ctx) == (
        "t.xlsx: no table rows 99-99"
    )
    with pytest.raises(ValueError, match="outside the domain documents"):
        tools.read_table("../../etc/passwd", 1, ctx=ctx)


def test_grep_searches_workbook_rows(tmp_path):
    ctx = _table_context(tmp_path)

    single = tools.grep("France", path="t.xlsx", ctx=ctx)
    assert "t.xlsx!Data:5: Country: France" in single

    by_glob = tools.grep("France", glob="*.xlsx", ctx=ctx)
    assert "t.xlsx!Data:5: Country: France" in by_glob

    assert tools.grep("zzzz", path="t.xlsx", ctx=ctx) == "(no matches)"
    with pytest.raises(RuntimeError):
        tools.grep("(", path="t.xlsx", ctx=ctx)


def test_grep_workbook_searches_cell_text_not_the_address(tmp_path):
    ctx = _table_context(tmp_path)
    # The sheet name and the path are citations, not cell text.
    assert tools.grep("Data", path="t.xlsx", ctx=ctx) == "(no matches)"
    # The citation prefix's row number is not cell text either.
    assert tools.grep("Data:5", path="t.xlsx", ctx=ctx) == "(no matches)"
    assert "France" in tools.grep("France", path="t.xlsx", ctx=ctx)


def test_grep_finds_an_uppercase_workbook_suffix(tmp_path):
    ctx = _table_context(tmp_path)
    (ctx.docs_dir / "t.xlsx").rename(ctx.docs_dir / "T.XLSX")
    output = tools.grep("France", glob="*", ctx=ctx)
    assert "T.XLSX!Data:5: Country: France" in output


def test_grep_skips_a_workbook_symlink_that_leaves_the_domain(tmp_path):
    ctx = _table_context(tmp_path)
    outside = tmp_path / "outside.xlsx"
    _workbook(outside)
    (ctx.docs_dir / "link.xlsx").symlink_to(outside)
    output = tools.grep("France", glob="*.xlsx", ctx=ctx)
    assert "outside" not in output
    assert "t.xlsx!Data:5: Country: France" in output


def test_read_table_is_specified_and_dispatched(tmp_path):
    ctx = _table_context(tmp_path)
    spec = next(
        item for item in tools.SPECS if item["function"]["name"] == "read_table"
    )
    assert spec["function"]["parameters"]["required"] == ["path", "row"]

    output = tools.dispatch(
        "read_table", {"path": "t.xlsx", "row": 5, "sheet": "Data"}, ctx
    )
    assert output.startswith("t.xlsx!Data:5: ")
    assert "France" in output
