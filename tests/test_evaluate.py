"""Gate-2 retrieval metrics at the tool's depth (``recall_file@5``, ...).

python3 -m pytest -q tests/test_evaluate.py
"""

import sqlite3
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

AGORA = Path(__file__).resolve().parents[1] / "domains" / "agora"

spec = spec_from_file_location("agora_index_evaluate", AGORA / "index" / "evaluate.py")
evaluate = module_from_spec(spec)
sys.modules[spec.name] = evaluate
spec.loader.exec_module(evaluate)

import embed  # noqa: E402
import harness.policy as policy  # noqa: E402
import search  # noqa: E402


def _task(domain: str, qid: str) -> evaluate.agora_tasks.Task:
    return evaluate.agora_tasks.Task(domain, qid, "q", "a", [])


def test_tool_depth_matches_the_harness_policy():
    assert evaluate.TOOL_K == policy.K
    assert search.K == policy.MAX_K


def test_tasks_in_split_keeps_only_the_requested_set():
    tasks = {
        ("A", "1"): _task("A", "1"),
        ("A", "2"): _task("A", "2"),
        ("B", "1"): _task("B", "1"),
    }
    kept = evaluate.tasks_in_split(tasks, {"evolve": ["A/1", "B/1"]}, "evolve")
    assert set(kept) == {("A", "1"), ("B", "1")}
    assert kept[("A", "1")].domain == "A"
    with pytest.raises(ValueError):
        evaluate.tasks_in_split(tasks, {"evolve": ["C/9"]}, "evolve")


def test_evaluate_uses_the_shared_query_builder():
    # Gate 2 must measure the same query the harness's search_docs will send.
    assert evaluate.match_expression is search.match_expression
    assert evaluate.search is search.search


def test_match_expression_drops_glue_and_quotes_terms():
    expression = evaluate.match_expression("What is the total of 4.2 percent?")
    assert expression == '"total" OR "4.2" OR "percent"'


def test_page_spans_run_until_the_next_marker():
    text = "intro\n<!-- pages 1-5 -->\none\ntwo\n<!-- pages 6-10 -->\nthree\n"
    spans = evaluate.page_spans(text)
    assert spans == [(1, 5, 2, 4), (6, 10, 5, 6)]


def test_ranks_find_file_and_region_separately(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate.build, "DATA_DIR", tmp_path)
    doc = tmp_path / "documents" / "Law" / "a.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("head\n<!-- pages 1-5 -->\nalpha\n<!-- pages 6-10 -->\nbeta\n")
    refs = [{"path": "documents/Law/a.md", "page_start": 6, "page_end": 10}]
    hits = [
        ("documents/Law/other.md", 1, 10),  # not gold
        ("documents/Law/a.md", 1, 2),  # gold file, page 1-5, not the region
        ("documents/Law/a.md", 4, 5),  # overlaps page 6-10
    ]
    assert evaluate.ranks(hits, refs, {}) == (2, 3)


def test_table_reference_without_a_row_is_not_scoreable(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate.build, "DATA_DIR", tmp_path)
    refs = [{"path": "documents/Law/t.csv", "page_start": None, "page_end": None}]
    hits = [("documents/Law/other.md", 1, 10), ("documents/Law/t.csv", 1, 2)]
    assert evaluate.ranks(hits, refs, {}) == (2, evaluate.NO_REGION)


@pytest.mark.parametrize("name", ["t.csv", "t.xlsx"])
def test_paged_table_reference_is_a_row_range(tmp_path, monkeypatch, name):
    monkeypatch.setattr(evaluate.build, "DATA_DIR", tmp_path)
    path = f"documents/Law/{name}"
    refs = [{"path": path, "page_start": 3, "page_end": 5}]
    assert evaluate.ranks([(path, 3, 4)], refs, {}) == (1, 1)
    assert evaluate.ranks([(path, 1, 2)], refs, {}) == (1, None)


def test_paged_xlsx_reference_uses_the_sheet_row():
    path = "documents/Law/t.xlsx"
    refs = [{"path": path, "page_start": 3, "page_end": 3}]
    hits = [(path, 9, 9)]  # global line 9, worksheet row 3
    assert evaluate.ranks(hits, refs, {}, rows={(path, 9, 9): (3, 3)}) == (1, 1)
    assert evaluate.ranks(hits, refs, {}) == (1, None)


def test_table_row_address_with_nulls_falls_back_to_lines():
    path = "documents/Law/t.csv"
    refs = [{"path": path, "page_start": 3, "page_end": 4}]
    hits = [(path, 3, 4)]
    assert evaluate.ranks(hits, refs, {}, rows={(path, 3, 4): (None, None)}) == (1, 1)
    assert evaluate.ranks(hits, refs, {}, rows={(path, 3, 4): (3, None)}) == (1, 1)


def test_missing_markdown_reference_does_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate.build, "DATA_DIR", tmp_path)
    refs = [{"path": "documents/Law/missing.md", "page_start": 1, "page_end": 2}]
    hits = [("documents/Law/other.md", 1, 1)]
    assert evaluate.ranks(hits, refs, {}) == (None, None)


def test_paged_markdown_half_range_does_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate.build, "DATA_DIR", tmp_path)
    doc = tmp_path / "documents" / "Law" / "a.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("<!-- pages 1-5 -->\nalpha\n", encoding="utf-8")
    refs = [{"path": "documents/Law/a.md", "page_start": 3, "page_end": None}]
    hits = [("documents/Law/a.md", 1, 2)]
    assert evaluate.ranks(hits, refs, {}) == (1, 1)


def test_region_recall_excludes_table_only_tasks():
    scored = [(1, evaluate.NO_REGION), (1, 1), (None, None)]
    files, regions, _ = evaluate._metrics(scored)
    assert files == pytest.approx(2 / 3)
    assert regions == 0.5
    markdown = evaluate.report({"A": scored}, "bm25", 1.0)
    assert "excludes 1 task(s)" in markdown
    assert "every xlsx/csv reference" not in markdown


def test_paged_reference_without_markers_falls_back_to_whole_doc(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate.build, "DATA_DIR", tmp_path)
    doc = tmp_path / "documents" / "Law" / "plain.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("no markers here\n")
    refs = [{"path": "documents/Law/plain.md", "page_start": 3, "page_end": 7}]
    hits = [("documents/Law/plain.md", 1, 1)]
    assert evaluate.ranks(hits, refs, {}) == (1, 1)


def test_report_scores_and_verdict():
    good = [(1, 1)] * 3
    bad = [(None, None)]
    markdown = evaluate.report({"A": good, "B": bad}, "bm25", 12.0)
    assert "| A | 3 | 1.000 | 1.000 | 1.000 |" in markdown
    assert "| **all** | 4 | 0.750 | 0.750 | 0.750 |" in markdown
    assert "PASS" in markdown and "Gate 2" in markdown
    assert "#14" in markdown  # the verdict names the next experiment


def test_rrf_prefers_a_chunk_that_both_rankers_found():
    both = (1, "documents/Law/a.md", 1, 1)
    bm25_only = (2, "documents/Law/b.md", 1, 1)
    dense_only = (3, "documents/Law/c.md", 1, 1)
    fused = search.reciprocal_rank_fusion([[bm25_only, both], [dense_only, both]], k=3)
    assert fused[0] == both
    assert {hit[0] for hit in fused} == {1, 2, 3}


def test_ablation_report_records_the_expected_order_and_verdict():
    good = {"A": [(1, 1)] * 2}
    weak = {"A": [(None, None)] * 2}
    runs = {"bm25": (weak, 1.0), "dense": (good, 2.0), "hybrid": (good, 3.0)}
    markdown = evaluate.ablation_report(runs, 6.0)
    assert (
        "| hybrid | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3 |" in markdown
    )
    assert "Ablation ordering holds" in markdown
    assert "PASS" in markdown


def test_paired_delta_is_paired_and_bounded():
    base = {"A": [(None, None), (1, 1)], "B": [(None, None)]}
    tuned = {"A": [(1, 1), (1, 1)], "B": [(1, 1)]}
    n, delta, low, high = evaluate.paired_delta(base, tuned, resamples=2000)
    assert n == 3
    assert delta == pytest.approx(2 / 3)
    assert 0.0 <= low <= delta <= high <= 1.0


def test_paired_delta_orders_tasks_the_same_way():
    base = {"A": [(None, None), (1, 1)], "B": [(1, 1)]}
    tuned = {"A": [(1, 1), (None, None)], "B": [(1, 1)]}
    _, delta, _, _ = evaluate.paired_delta(base, tuned, resamples=100)
    assert delta == 0.0


def test_ablation_report_records_rerank_delta_and_ci():
    base = {"A": [(None, None), (1, 1), (2, 2), (None, None)]}
    tuned = {"A": [(1, 1), (1, 1), (2, 2), (None, None)]}
    runs = {"hybrid": (base, 1.0), "hybrid+rerank": (tuned, 1.5)}
    markdown = evaluate.ablation_report(runs, 2.0, rerank_seconds=0.5, rerank_calls=4)
    assert "Rerank delta at the tool depth: recall_file@5 +0.250" in markdown
    assert "Rerank delta at top-10: recall_file@10 +0.250" in markdown
    assert "95% CI" in markdown
    assert "Score latency: 0.5s over 4 calls (125.0 ms/task)" in markdown
    assert "Rerank clears both file and region recall at the gate" in markdown


def test_rerank_requires_the_hybrid_mode(capsys):
    with pytest.raises(SystemExit):
        evaluate.main(["--mode", "bm25", "--rerank"])
    assert "--mode hybrid" in capsys.readouterr().err


def test_main_defaults_to_the_evolve_split(tmp_path, monkeypatch):
    tasks = {
        ("A", "1"): _task("A", "1"),
        ("A", "2"): _task("A", "2"),
        ("A", "3"): _task("A", "3"),
    }
    split = {"smoke": [], "evolve": ["A/1", "A/2"], "heldout": ["A/3"]}
    monkeypatch.setattr(evaluate.agora_tasks, "load_tasks", lambda: dict(tasks))
    monkeypatch.setattr(evaluate.agora_split, "load_split", lambda: split)
    seen = {}

    def fake_evaluate(domains, all_tasks, **kwargs):
        seen["tasks"] = set(all_tasks)
        return {"A": [(1, 1)] * len(all_tasks)}

    monkeypatch.setattr(evaluate, "evaluate", fake_evaluate)
    evaluate.main(["--mode", "bm25", "--out", str(tmp_path / "evolve.md")])
    assert seen["tasks"] == {("A", "1"), ("A", "2")}

    evaluate.main(
        ["--split", "heldout", "--mode", "bm25", "--out", str(tmp_path / "heldout.md")]
    )
    assert seen["tasks"] == {("A", "3")}


def test_main_runs_a_weighted_hybrid_pass_per_preset(tmp_path, monkeypatch):
    tasks = {("A", "1"): _task("A", "1")}
    split = {"smoke": [], "evolve": ["A/1"], "heldout": []}
    monkeypatch.setattr(evaluate.agora_tasks, "load_tasks", lambda: dict(tasks))
    monkeypatch.setattr(evaluate.agora_split, "load_split", lambda: split)

    class Embedder:
        def describe(self):
            return "fake embedder"

    monkeypatch.setattr(embed, "EmbeddingGemma", Embedder)
    calls = []

    def fake_evaluate(domains, all_tasks, **kwargs):
        calls.append(kwargs.get("weights"))
        return {"A": [(1, 1)]}

    monkeypatch.setattr(evaluate, "evaluate", fake_evaluate)
    out = tmp_path / "report.md"
    evaluate.main(
        [
            "--mode",
            "hybrid",
            "--rrf-weights",
            "1:0.5",
            "--rrf-weights",
            "1:2",
            "--out",
            str(out),
        ]
    )
    assert calls == [None, (1.0, 0.5), (1.0, 2.0)]
    markdown = out.read_text(encoding="utf-8")
    assert "RRF sweep (bm25:dense), no rerank:" in markdown
    assert "hybrid (RRF 1:0.5)" in markdown and "hybrid (RRF 1:2)" in markdown
    assert "| hybrid (RRF" not in markdown


def test_split_argument_has_no_all_option(capsys):
    with pytest.raises(SystemExit) as exit_info:
        evaluate.main(["--split", "all"])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "evolve" in err and "heldout" in err and "smoke" in err


def test_ablation_report_marks_the_rerank_as_measured():
    scored = [(1, None)] * 5 + [(1, 1)] * 3 + [(None, None)] * 2
    runs = {"hybrid": ({"A": scored}, 1.0), "hybrid+rerank": ({"A": list(scored)}, 1.0)}
    markdown = evaluate.ablation_report(runs, 2.0)
    assert "measured below" in markdown
    assert "worth measuring" not in markdown


def test_report_names_the_requested_depth():
    markdown = evaluate.report({"A": [(1, 1)]}, "hybrid", 1.0, k=5)
    assert "top-5 chunks" in markdown
    assert "recall_file@5" in markdown
    assert "recall_file@10" not in markdown
    assert "Gate 2 (recall_file@5" in markdown

    deeper = evaluate.report({"A": [(1, 1)]}, "hybrid", 1.0, k=10)
    assert "top-5 and top-10 chunks" in deeper
    assert "recall_file@5" in deeper
    assert "recall_file@10" in deeper


def test_heldout_report_prints_the_phase_6_banner():
    scored = {"A": [(1, 1)]}
    heldout = evaluate.report(scored, "hybrid", 1.0, split="heldout")
    assert "Phase 6 only, not for tuning" in heldout
    evolve = evaluate.report(scored, "hybrid", 1.0, split="evolve")
    assert "Phase 6 only, not for tuning" not in evolve
    ablation = evaluate.ablation_report({"hybrid": (scored, 1.0)}, 1.0, split="heldout")
    assert "Phase 6 only, not for tuning" in ablation


def test_at_depth_counts_only_ranks_inside_the_prefix():
    per_domain = {"A": [(7, 7), (1, 1)]}
    assert evaluate.at_depth(per_domain, 5) == {"A": [(None, None), (1, 1)]}
    markdown = evaluate.ablation_report({"hybrid": (per_domain, 1.0)}, 1.0)
    assert (
        "| hybrid | 2 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 | 0.571 | 1 |" in markdown
    )


def test_ablation_report_applies_the_rerank_pin_rule():
    base = {"A": [(1, 1)] * 4}
    runs = {"hybrid": (base, 1.0), "hybrid+rerank": ({"A": [(None, None)] * 4}, 1.0)}
    markdown = evaluate.ablation_report(runs, 2.0, split="evolve")
    assert (
        "Rerank pin (issue #33 rule: keep on unless the evolve file-recall CI "
        "at the tool depth lies entirely below zero): off by rule."
    ) in markdown

    runs["hybrid+rerank"] = (base, 1.0)
    markdown = evaluate.ablation_report(runs, 2.0, split="evolve")
    assert (
        "Rerank pin (issue #33 rule: keep on unless the evolve file-recall CI "
        "at the tool depth lies entirely below zero): keep on."
    ) in markdown
    assert "Rerank pin" not in evaluate.ablation_report(runs, 2.0, split="heldout")


def test_ablation_report_shows_the_best_rrf_preset_once():
    base = {"A": [(2, 2), (None, None)]}
    full = {"A": [(1, 1), (1, 1)]}
    runs = {
        "hybrid": (base, 1.0),
        "hybrid (RRF 1:0.5)": (full, 1.0),
        "hybrid (RRF 1:2)": (base, 1.0),
    }
    markdown = evaluate.ablation_report(runs, 2.0)
    lines = markdown.splitlines()
    hybrid_row = next(
        index for index, line in enumerate(lines) if line.startswith("| hybrid |")
    )
    assert lines[hybrid_row + 1].startswith("| hybrid (RRF 1:0.5) |")
    assert markdown.count("| hybrid (RRF 1:0.5) |") == 1
    assert "| hybrid (RRF 1:2) |" not in markdown
    prose = next(line for line in lines if line.startswith("RRF sweep"))
    assert "hybrid (RRF 1:2)" in prose
    assert "Not adopted: the tool path keeps 1:1 (issue #33 follow-up)." in prose

    default = evaluate.ablation_report(
        {
            "hybrid": (base, 1.0),
            "hybrid (RRF 1:0.5)": (base, 1.0),
            "hybrid (RRF 1:2)": (base, 1.0),
        },
        2.0,
    )
    assert "| hybrid (RRF" not in default
    assert "the default `hybrid` (1:1) wins" in default

    better = evaluate.ablation_report(
        {
            "hybrid": (full, 1.0),
            "hybrid (RRF 1:0.5)": (base, 1.0),
            "hybrid (RRF 1:2)": (base, 1.0),
        },
        2.0,
    )
    assert "| hybrid (RRF" not in better
    assert "the default `hybrid` (1:1) wins" in better


def test_cli_rejects_invalid_k_and_rrf_weights(capsys):
    def rejected(argv, message):
        with pytest.raises(SystemExit) as exit_info:
            evaluate.main(argv)
        assert exit_info.value.code == 2
        assert message in capsys.readouterr().err

    rejected(["--mode", "hybrid", "--rrf-weights", "1"], "expected BM25:DENSE")
    rejected(["--mode", "hybrid", "--rrf-weights", "1:2:3"], "expected BM25:DENSE")
    rejected(["--mode", "hybrid", "--rrf-weights", "abc:1"], "must be numbers")
    rejected(["--mode", "hybrid", "--rrf-weights=-1:1"], "non-negative and finite")
    rejected(["--mode", "hybrid", "--rrf-weights", "0:0"], "must not both be zero")
    rejected(["--mode", "hybrid", "--rrf-weights", "1:1"], "equal weights")
    rejected(["--mode", "bm25", "--rrf-weights", "1:2"], "needs the hybrid mode")
    rejected(["--k", "4"], "at least 5")


def _search_db(path, hits):
    """A chunks table with the metadata ``hybrid_ranked`` rereads."""
    con = sqlite3.connect(path)
    con.executescript(search.build.SCHEMA)
    con.executemany(
        "INSERT INTO chunks (chunk_id, domain, doc_path, line_start, line_end,"
        " heading_path, text, cjk, numbers) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                hit[0],
                "",
                hit[1],
                hit[2],
                hit[3],
                f"Heading {hit[0]}",
                f"text {hit[0]}",
                "",
                "",
            )
            for hit in hits
        ],
    )
    con.commit()
    return con


def _fuse(monkeypatch, hits):
    monkeypatch.setattr(search, "bm25_chunks", lambda con, query, k: hits)
    monkeypatch.setattr(search, "dense_chunks", lambda con, vector, k: hits)


class FixedReranker:
    def __init__(self, scores):
        self.scores = scores

    def score(self, query, documents):
        assert len(documents) == len(self.scores)
        return list(self.scores)


def test_hybrid_top_k_is_a_prefix_of_the_deeper_ranking(tmp_path, monkeypatch):
    hits = [
        (index, f"documents/{doc}.md", index, index)
        for index, doc in enumerate("AAAAABBBBBCCCCCDDDDDEEEEE", 1)
    ]
    con = _search_db(tmp_path / "index.sqlite", hits)
    try:
        _fuse(monkeypatch, hits)
        for reranker in (None, FixedReranker(list(range(len(hits), 0, -1)))):
            deep = search.hybrid_chunks(
                con, "q", [0.0], k=10, depth=len(hits), reranker=reranker
            )
            shallow = search.hybrid_chunks(
                con, "q", [0.0], k=5, depth=len(hits), reranker=reranker
            )
            assert deep[:5] == shallow
    finally:
        con.close()


def test_hybrid_chunks_passes_rrf_weights_through(tmp_path, monkeypatch):
    hits = {1: (1, "documents/a.md", 1, 1), 2: (2, "documents/b.md", 1, 1)}
    con = _search_db(tmp_path / "index.sqlite", list(hits.values()))
    try:
        monkeypatch.setattr(
            search, "bm25_chunks", lambda con, query, k: [hits[2], hits[1]]
        )
        monkeypatch.setattr(
            search, "dense_chunks", lambda con, vector, k: [hits[1], hits[2]]
        )

        def order(weights):
            return [
                hit[0]
                for hit in search.hybrid_chunks(
                    con, "q", [0.0], k=2, depth=2, weights=weights
                )
            ]

        assert order(None) == order((1.0, 1.0)) == [1, 2]
        assert order((2.0, 1.0)) == [2, 1]
        assert order((1.0, 2.0)) == [1, 2]
    finally:
        con.close()


def test_evaluate_passes_the_rrf_weights_to_hybrid_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate.build, "INDEX_DIR", tmp_path)
    con = _search_db(tmp_path / f"{evaluate.build._slug('A')}.sqlite", [])
    con.close()
    seen = {}

    def fake_hybrid(con, query, vector, k, depth, reranker, **kwargs):
        seen.update(kwargs)
        return []

    class Embedder:
        def encode_queries(self, queries):
            return [[0.0] for _ in queries]

    monkeypatch.setattr(evaluate, "hybrid_chunks", fake_hybrid)
    evaluate.evaluate(
        ["A"],
        {("A", "1"): _task("A", "1")},
        mode="hybrid",
        embedder=Embedder(),
        k=5,
        weights=(1.0, 2.0),
    )
    assert seen["weights"] == (1.0, 2.0)


def test_evaluate_uses_the_sheet_row_from_the_index(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate.build, "INDEX_DIR", tmp_path)
    path = "documents/A/t.xlsx"
    con = _search_db(
        tmp_path / f"{evaluate.build._slug('A')}.sqlite", [(1, path, 9, 9)]
    )
    con.execute("UPDATE chunks SET sheet='Data', row=3, row_end=3 WHERE chunk_id=1")
    con.commit()
    con.close()
    task = evaluate.agora_tasks.Task(
        "A", "1", "q", "a", [{"path": path, "page_start": 3, "page_end": 3}]
    )

    def fake_bm25(con, query, k):
        return [(1, path, 9, 9)]

    monkeypatch.setattr(evaluate, "bm25_chunks", fake_bm25)
    assert evaluate.evaluate(["A"], {("A", "1"): task}, mode="bm25") == {"A": [(1, 1)]}


def test_ranked_results_cap_chunks_per_document(tmp_path, monkeypatch):
    hits = (
        [(index, "documents/A.md", index, index) for index in range(1, 6)]
        + [(index, "documents/B.md", index, index) for index in range(6, 11)]
        + [(index, "documents/C.md", index, index) for index in range(11, 16)]
    )
    con = _search_db(tmp_path / "index.sqlite", hits)
    try:
        _fuse(monkeypatch, hits)
        ranked = search.hybrid_ranked(
            con,
            "q",
            [0.0],
            k=5,
            depth=len(hits),
            reranker=FixedReranker(list(range(len(hits), 0, -1))),
        )
        docs = [hit[1] for hit, _ in ranked]
        assert len(docs) == 5
        assert [
            docs.count(doc)
            for doc in ("documents/A.md", "documents/B.md", "documents/C.md")
        ] == [2, 2, 1]
    finally:
        con.close()


def test_best_score_below_the_floor_returns_no_hits(tmp_path, monkeypatch):
    hits = [(index, f"documents/{index}.md", index, index) for index in range(1, 6)]
    con = _search_db(tmp_path / "index.sqlite", hits)
    try:
        _fuse(monkeypatch, hits)
        ranked = search.hybrid_ranked(
            con,
            "q",
            [0.0],
            k=5,
            depth=len(hits),
            reranker=FixedReranker([search.MIN_RERANK_SCORE / 2] * len(hits)),
        )
        assert ranked == []

        kept = search.hybrid_ranked(
            con,
            "q",
            [0.0],
            k=5,
            depth=len(hits),
            reranker=FixedReranker([search.MIN_RERANK_SCORE] * len(hits)),
        )
        assert len(kept) == len(hits)
    finally:
        con.close()


def test_confidence_label_is_coarse():
    assert search.confidence(None) is None
    assert search.confidence(search.HIGH_RERANK_SCORE) == "high"
    assert search.confidence(search.HIGH_RERANK_SCORE - 0.01) == "low"
