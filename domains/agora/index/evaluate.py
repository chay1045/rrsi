"""Gate 2: retrieval quality with zero rollouts -- no GPU, no policy, no judge.

    python3 domains/agora/index/evaluate.py --mode bm25 --out ../../docs/retrieval.md
    python3 domains/agora/index/evaluate.py --split evolve --mode hybrid --rerank

Modes: ``bm25``, ``dense`` and ``hybrid``. Repeat ``--mode`` to write one
ablation report. Dense and hybrid need ``build.py --embed`` and the local
EmbeddingGemma 2 text tower.

The gate loads the frozen split (``--split``, default ``evolve``); there is no
all-task mode. ``--split heldout`` is the Phase 6 check and prints a "not for
tuning" banner; ``--split smoke`` is a wiring check. Every report scores the
tool's depth first (``TOOL_K = 5``, the ``search_docs`` default) and the deepest
depth second (``--k``, default 10). One pass at the deepest depth supplies both
columns, because the hybrid ranking is prefix-stable.

``--rerank`` adds a ``hybrid+rerank`` run next to ``hybrid``: the RRF top-50 is
rescored by the Qwen3-Reranker service (issue #15), and the report states the
recall delta, a paired-bootstrap confidence interval and the score latency at
both depths. On the evolve split it also applies the rerank pin rule to the
file-recall interval at the tool depth.

``--rrf-weights BM25:DENSE`` (repeatable) adds one hybrid pass per preset with
weighted reciprocal rank fusion. The report keeps only the best preset as an
ablation row and names the rest in prose. Weighted runs are never reranked, and
the tool path keeps the default 1:1 weights.

For every task, retrieve the top-``k`` chunks (``--k``, default 10) and score:

    recall_file@d    a retrieved chunk's doc_path is one of the task's reference_files
    recall_region@d  ... and the chunk's line range (or, for a table with a row
                     range, its worksheet row) overlaps the gold range
    MRR@d            mean reciprocal rank of the first gold-file chunk

``d`` is 5 and the requested ``--k``.

Gold pages become line ranges through the ``<!-- pages a-b -->`` markers Agora's
parser left in the markdown; a paged reference to a file without markers falls
back to whole-document hits. A paged xlsx/csv reference is a row/record range
when the index has the address columns, and an xlsx/csv reference with no range
is excluded from ``recall_region`` (``recall_file`` still counts it).
"""

from __future__ import annotations

import argparse
import math
import random
import re
import sqlite3
import sys
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build  # same directory, shares INDEX_DIR/DATA_DIR
from search import (
    DEPTH,
    K,
    bm25_chunks,
    dense_chunks,
    hybrid_chunks,  # noqa: F401
    default_reranker,
    match_expression,  # noqa: F401  (re-exported: test_evaluate asserts identity)
    search,  # noqa: F401
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tasks as agora_tasks  # noqa: E402  (path insert must come first)
import split as agora_split  # noqa: E402

GATE = 0.70
TOOL_K = 5  # harness/policy.py: K, the search_docs default. Copied, not imported:
# frozen index/ code must not depend on the evolvable harness.
# tests/test_evaluate.py keeps the two values equal.
MODES = ("bm25", "dense", "hybrid")
RRF_PREFIX = "hybrid (RRF "
PAGE = re.compile(r"<!-- pages (\d+)-(\d+) -->")

WHOLE_DOC = [(1, 1 << 60)]
NO_REGION = 0  # Not a rank (ranks start at 1): no reference of the task
# has a scoreable region. Excluded from recall_region.


def page_spans(text: str) -> list[tuple[int, int, int, int]]:
    """``[(page_start, page_end, line_start, line_end)]`` from page markers."""
    lines = text.splitlines()
    spans: list[tuple[int, int, int, int]] = []
    for number, line in enumerate(lines, 1):
        found = PAGE.fullmatch(line.strip())
        if not found:
            continue
        if spans:
            start, end, first, _ = spans[-1]
            spans[-1] = (start, end, first, number - 1)
        spans.append((int(found[1]), int(found[2]), number, len(lines)))
    return spans


def region_lines(
    doc_path: str,
    page_start: int | None,
    page_end: int | None,
    cache: dict[str, list[tuple[int, int, int, int]]],
) -> list[tuple[int, int]]:
    """Line ranges of a gold reference.

    md with pages: the page-marker ranges, or the whole document when the file
    has no marker or cannot be read. md without pages: the whole document.
    xlsx/csv with pages: ``[(page_start, page_end)]`` as one row/record range.
    xlsx/csv without pages: ``[]`` (not scoreable). Any other suffix keeps the
    old whole-document fallback.
    """
    suffix = Path(doc_path).suffix.lower()
    if suffix in {".xlsx", ".csv"}:
        if page_start is None:
            return []
        return [(page_start, page_end if page_end is not None else page_start)]
    if suffix != ".md":
        return WHOLE_DOC
    if page_start is None:
        return WHOLE_DOC
    if doc_path not in cache:
        path = build.DATA_DIR / doc_path
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            cache[doc_path] = []
            return WHOLE_DOC
        cache[doc_path] = page_spans(text)
    spans = cache[doc_path]
    if not spans:
        return WHOLE_DOC
    last_page = page_end if page_end is not None else page_start
    return [
        (first, last)
        for start, end, first, last in spans
        if start <= last_page and end >= page_start
    ]


def _row_addresses(
    con: sqlite3.Connection, hits: list[tuple[int, str, int, int]]
) -> dict[tuple[str, int, int], tuple[int | None, int | None]]:
    """``(doc_path, line_start, line_end)`` -> ``(row, row_end)`` for the hits.

    Only indexes built with the issue #29 address columns have the rows; the
    caller checks the columns first.
    """
    if not hits:
        return {}
    marks = ",".join("?" * len(hits))
    found = con.execute(
        f"SELECT chunk_id, row, row_end FROM chunks WHERE chunk_id IN ({marks})",
        [hit[0] for hit in hits],
    ).fetchall()
    by_id = {chunk_id: (row, row_end) for chunk_id, row, row_end in found}
    return {
        (doc_path, line_start, line_end): by_id.get(chunk_id)
        for chunk_id, doc_path, line_start, line_end in hits
    }


def ranks(
    hits: list[tuple[str, int, int]],
    refs: list[dict],
    cache: dict[str, list[tuple[int, int, int, int]]],
    rows: dict[tuple[str, int, int], tuple[int | None, int | None]] | None = None,
) -> tuple[int | None, int | None]:
    """1-based rank of the first gold-file chunk and first gold-region chunk.

    A paged xlsx/csv reference is a row/record range. When ``rows`` carries the
    chunk's sheet-local row address, a table reference is compared with that
    row; otherwise (an old index, or a direct caller) it falls back to the line
    range. The gold data names no sheet, so a paged xlsx reference matches the
    row in any sheet. The region rank is ``NO_REGION`` when no reference has a
    scoreable region; it stays ``None`` when a scoreable region exists but no
    hit reaches it.
    """
    regions = [
        (
            ref["path"],
            first,
            last,
            Path(ref["path"]).suffix.lower() in {".xlsx", ".csv"},
        )
        for ref in refs
        for first, last in region_lines(
            ref["path"], ref.get("page_start"), ref.get("page_end"), cache
        )
    ]
    file_rank = region_rank = None
    for position, (doc_path, line_start, line_end) in enumerate(hits, 1):
        for ref in refs:
            if ref["path"] != doc_path:
                continue
            file_rank = file_rank or position
            address = rows.get((doc_path, line_start, line_end)) if rows else None
            for path, first, last, is_table in regions:
                if path != doc_path:
                    continue
                if is_table and address and address[0] is not None:
                    start = address[0]
                    end = address[1] if address[1] is not None else start
                else:
                    start, end = line_start, line_end
                if start <= last and first <= end:
                    region_rank = region_rank or position
                    break
            break
        if file_rank and region_rank:
            break
    return file_rank, region_rank if regions else NO_REGION


def evaluate(
    domains: list[str],
    all_tasks: dict[tuple[str, str], agora_tasks.Task],
    mode: str = "bm25",
    embedder=None,
    depth: int = DEPTH,
    reranker=None,
    k: int = K,
    weights: Sequence[float] | None = None,
) -> dict[str, list[tuple[int | None, int | None]]]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {', '.join(MODES)}")
    if mode != "bm25" and embedder is None:
        raise ValueError(f"mode {mode!r} needs an embedder")
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    per_domain: dict[str, list[tuple[int | None, int | None]]] = {}
    for domain in domains:
        db_path = build.INDEX_DIR / f"{build._slug(domain)}.sqlite"
        if not db_path.exists():
            raise FileNotFoundError(f"{domain}: no index at {db_path} (run build.py)")
        rows = [task for task in all_tasks.values() if task.domain == domain]
        if not rows:
            raise FileNotFoundError(f"{domain}: no tasks in {agora_tasks.TASKS_DIR}")
        cache: dict[str, list[tuple[int, int, int, int]]] = {}
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            columns = {row[1] for row in con.execute("PRAGMA table_info(chunks)")}
            has_rows = {"row", "row_end"} <= columns
            vectors = (
                embedder.encode_queries([task.query for task in rows])
                if mode != "bm25"
                else None
            )
            scored = []
            for position, task in enumerate(rows):
                if mode == "bm25":
                    found = bm25_chunks(con, task.query, k)
                elif mode == "dense":
                    found = dense_chunks(con, vectors[position], k)
                else:
                    found = hybrid_chunks(
                        con,
                        task.query,
                        vectors[position],
                        k,
                        depth,
                        reranker,
                        weights=weights,
                    )
                hits = [
                    (doc_path, line_start, line_end)
                    for _, doc_path, line_start, line_end in found
                ]
                scored.append(
                    ranks(
                        hits,
                        task.refs,
                        cache,
                        rows=_row_addresses(con, found) if has_rows else None,
                    )
                )
            per_domain[domain] = scored
        finally:
            con.close()
        print(f"{domain}: {len(rows)} tasks ({mode})", file=sys.stderr)
    return per_domain


def tasks_in_split(
    all_tasks: dict[tuple[str, str], agora_tasks.Task], split: dict, name: str
) -> dict[tuple[str, str], agora_tasks.Task]:
    """The corpus tasks whose ``Task.id`` is in ``split[name]``."""
    wanted = set(split[name])
    present = {task.id for task in all_tasks.values()}
    missing = sorted(wanted - present)
    if missing:
        raise ValueError(
            f"split {name!r} names task(s) not in the corpus: {', '.join(missing)}"
        )
    return {key: task for key, task in all_tasks.items() if task.id in wanted}


def _depths(k: int) -> list[int]:
    return [TOOL_K] if k == TOOL_K else [TOOL_K, k]


def _rrf_label(weights: Sequence[float]) -> str:
    return f"{RRF_PREFIX}{weights[0]:g}:{weights[1]:g})"


def _rrf_weights(text: str) -> tuple[float, float]:
    """``BM25:DENSE`` for ``--rrf-weights``; equal weights duplicate ``hybrid``."""
    parts = text.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"expected BM25:DENSE, got {text!r}")
    try:
        weights = (float(parts[0]), float(parts[1]))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"weights must be numbers, got {text!r}"
        ) from None
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise argparse.ArgumentTypeError(
            f"weights must be non-negative and finite, got {text!r}"
        )
    if not any(weights):
        raise argparse.ArgumentTypeError("weights must not both be zero")
    if weights[0] == weights[1]:
        raise argparse.ArgumentTypeError(
            "equal weights are the default hybrid row; pass a different preset"
        )
    return weights


def _clip(
    scored: list[tuple[int | None, int | None]], depth: int
) -> list[tuple[int | None, int | None]]:
    return [
        (
            file_rank if file_rank is not None and file_rank <= depth else None,
            region_rank if region_rank is not None and region_rank <= depth else None,
        )
        for file_rank, region_rank in scored
    ]


def at_depth(
    per_domain: dict[str, list[tuple[int | None, int | None]]], depth: int
) -> dict[str, list[tuple[int | None, int | None]]]:
    """A rank above ``depth`` becomes a miss; the stored rank is unchanged."""
    return {domain: _clip(scored, depth) for domain, scored in per_domain.items()}


def _excluded(scored: list[tuple[int | None, int | None]]) -> int:
    """Tasks with ``region_rank == NO_REGION``."""
    return sum(1 for _, region_rank in scored if region_rank == NO_REGION)


def _metrics(scored: list[tuple[int | None, int | None]]) -> tuple[float, float, float]:
    n = len(scored)
    files = sum(1 for file_rank, _ in scored if file_rank is not None) / n
    regions = [region_rank for _, region_rank in scored if region_rank != NO_REGION]
    region_hits = sum(1 for region_rank in regions if region_rank is not None)
    region_recall = region_hits / len(regions) if regions else 0.0
    mrr = sum(1 / file_rank for file_rank, _ in scored if file_rank is not None) / n
    return files, region_recall, mrr


SPLIT_NOTES = {
    "heldout": (
        "> **HELDOUT SPLIT — Phase 6 only, not for tuning.** This report is "
        "the final check after Phase 6. Do not use it to select retrieval "
        "settings (issue #33)."
    ),
    "smoke": "Smoke split: a wiring check, not a gate.",
}


def _header(
    split: str, tasks: int, k: int, elapsed: float, mode: str | None = None
) -> list[str]:
    depths = _depths(k)
    span = (
        f"top-{depths[0]}"
        if len(depths) == 1
        else f"top-{depths[0]} and top-{depths[1]}"
    )
    lead = f"Mode `{mode}`. Split" if mode else "Split"
    lines = [
        "# Retrieval quality (Gate 2)",
        "",
        f"{lead} `{split}` ({tasks} tasks), {span} chunks, "
        f"generated {date.today().isoformat()} in {elapsed:.0f}s.",
        "",
    ]
    note = SPLIT_NOTES.get(split)
    if note:
        lines += [note, ""]
    return lines


def _row(label: str, scored: list[tuple[int | None, int | None]]) -> str:
    n = len(scored)
    files, regions, mrr = _metrics(scored)
    return f"| {label} | {n} | {files:.3f} | {regions:.3f} | {mrr:.3f} |"


def _overall(
    per_domain: dict[str, list[tuple[int | None, int | None]]],
) -> tuple[float, float, float]:
    everything = [pair for scored in per_domain.values() for pair in scored]
    return _metrics(everything)


def _depth_row(
    label: str, scored: list[tuple[int | None, int | None]], depths: list[int]
) -> str:
    n = len(scored)
    cells = []
    for depth in depths:
        files, regions, mrr = _metrics(_clip(scored, depth))
        cells.extend(f"{value:.3f}" for value in (files, regions, mrr))
    return f"| {label} | {n} | " + " | ".join(cells) + " |"


class TimedReranker:
    """Reranker proxy that times only the ``/score`` calls."""

    def __init__(self, reranker):
        self.reranker = reranker
        self.seconds = 0.0
        self.calls = 0

    def score(self, query: str, documents: list[str]) -> list[float]:
        started = time.perf_counter()
        try:
            return self.reranker.score(query, documents)
        finally:
            self.seconds += time.perf_counter() - started
            self.calls += 1


def paired_delta(
    per_domain: dict[str, list[tuple[int | None, int | None]]],
    other: dict[str, list[tuple[int | None, int | None]]],
    resamples: int = 10_000,
    seed: int = 0,
) -> tuple[int, float, float, float]:
    """Observed change in file recall and its paired-bootstrap 95% CI.

    Both mappings are flattened in the same domain/task order, so each task is
    compared with itself. A rank is 1 for a file hit and 0 for a miss; the
    percentile interval comes from resampling those paired differences.
    """
    base = [
        1 if file_rank is not None else 0
        for scored in per_domain.values()
        for file_rank, _ in scored
    ]
    tuned = [
        1 if file_rank is not None else 0
        for scored in other.values()
        for file_rank, _ in scored
    ]
    if len(base) != len(tuned):
        raise ValueError(f"paired run has {len(tuned)} tasks, expected {len(base)}")
    if not base:
        raise ValueError("no tasks to compare")
    deltas = [after - before for before, after in zip(base, tuned)]
    observed = sum(deltas) / len(deltas)
    rng = random.Random(seed)
    samples = sorted(
        sum(deltas[rng.randrange(len(deltas))] for _ in deltas) / len(deltas)
        for _ in range(resamples)
    )
    low = samples[int(0.025 * resamples)]
    high = samples[int(0.975 * resamples) - 1]
    return len(deltas), observed, low, high


def report(
    per_domain: dict[str, list[tuple[int | None, int | None]]],
    mode: str,
    elapsed: float,
    k: int = K,
    split: str = "evolve",
) -> str:
    everything = [pair for scored in per_domain.values() for pair in scored]
    depths = _depths(k)
    columns = " | ".join(
        f"recall_file@{depth} | recall_region@{depth} | MRR@{depth}" for depth in depths
    )
    lines = [
        *_header(split, len(everything), k, elapsed, mode),
        f"| domain | tasks | {columns} |",
        "|" + "---|" * (2 + 3 * len(depths)),
        *[_depth_row(domain, scored, depths) for domain, scored in per_domain.items()],
        _depth_row("**all**", everything, depths),
        "",
    ]
    recall_file, recall_region, _ = _overall(at_depth(per_domain, TOOL_K))
    lines.append(
        f"Gate 2 (recall_file@{TOOL_K} >= {GATE:.2f}): "
        f"**{'PASS' if recall_file >= GATE else 'FAIL'}** ({recall_file:.3f})."
    )
    if recall_file < GATE:
        if mode == "bm25":
            lines.append(
                "#14 (dense/hybrid) is needed: BM25 misses whole documents, and reranking "
                "cannot recover files it never retrieved."
            )
        else:
            lines.append(
                f"Mode `{mode}` is below the gate; record the plateau or "
                "re-index once with a different embedder."
            )
    elif recall_region < GATE:
        lines.append(
            f"File recall clears the gate but region recall does not ({recall_region:.3f}); "
            f"#15 (reranker) is worth measuring before agents run."
        )
    else:
        if mode == "bm25":
            lines.append(
                "#14 and #15 are not needed to clear Gate 2; "
                "keep them as later ablations."
            )
        else:
            lines.append("File and region recall both clear the gate.")
    lines.append("")
    lines.append(
        "Caveat: gold pages are mapped to lines through `<!-- pages a-b -->` markers; "
        "paged references to markdown without markers or unreadable files fall back "
        "to whole-document hits. A paged xlsx/csv reference is a row/record range "
        "when the index has the address columns; a paged xlsx reference names no "
        "sheet, so it matches the row in any sheet. An xlsx/csv reference without a "
        "range is excluded from recall_region."
    )
    excluded = _excluded(everything)
    if excluded:
        lines.append(
            f"recall_region excludes {excluded} task(s) without a scoreable region "
            f"(xlsx/csv references with no row range); recall_file includes them."
        )
    return "\n".join(lines) + "\n"


def _summary_row(
    label: str,
    per_domain: dict[str, list[tuple[int | None, int | None]]],
    seconds: float,
    tasks: int,
    depths: list[int],
) -> str:
    cells = []
    for depth in depths:
        cells.extend(f"{value:.3f}" for value in _overall(at_depth(per_domain, depth)))
    return f"| {label} | {tasks} | " + " | ".join(cells) + f" | {seconds:.0f} |"


def _best_rrf(
    metrics: dict[str, tuple[float, float, float]], weighted: list[str]
) -> str:
    """Highest recall_file, then MRR, then region; the default ``hybrid`` wins ties."""

    def key(label: str) -> tuple[float, float, float]:
        files, regions, mrr = metrics[label]
        return files, mrr, regions

    return max(["hybrid", *weighted], key=key)


def _rrf_prose(
    metrics: dict[str, tuple[float, float, float]], weighted: list[str], best: str
) -> str:
    outcome = (
        "the default `hybrid` (1:1) wins"
        if best == "hybrid"
        else f"`{best}` wins on recall_file@{TOOL_K}, then MRR@{TOOL_K}, "
        f"then recall_region@{TOOL_K}"
    )
    others = [label for label in weighted if label != best]
    line = f"RRF sweep (bm25:dense), no rerank: {outcome}"
    if others:
        cells = "; ".join(
            f"`{label}` {metrics[label][0]:.3f}/{metrics[label][1]:.3f}/"
            f"{metrics[label][2]:.3f}"
            for label in others
        )
        line += (
            f". Not in the table (recall_file@{TOOL_K}/recall_region@{TOOL_K}/"
            f"MRR@{TOOL_K}): {cells}"
        )
    return line + ". Not adopted: the tool path keeps 1:1 (issue #33 follow-up)."


def ablation_report(
    runs: dict[str, tuple[dict[str, list[tuple[int | None, int | None]]], float]],
    elapsed: float,
    rerank_seconds: float = 0.0,
    rerank_calls: int = 0,
    k: int = K,
    split: str = "evolve",
) -> str:
    """One report for repeated ``--mode`` flags: summary, per-domain tables, verdict."""
    first = next(iter(runs.values()))[0]
    tasks = sum(len(scored) for scored in first.values())
    depths = _depths(k)
    columns = " | ".join(
        f"recall_file@{depth} | recall_region@{depth} | MRR@{depth}" for depth in depths
    )
    lines = [
        *_header(split, tasks, k, elapsed),
        "## Ablation",
        "",
        f"| mode | tasks | {columns} | seconds |",
        "|" + "---|" * (3 + 3 * len(depths)),
    ]
    metrics: dict[str, tuple[float, float, float]] = {
        label: _overall(at_depth(per_domain, TOOL_K))
        for label, (per_domain, _) in runs.items()
    }
    weighted = [label for label in runs if label.startswith(RRF_PREFIX)]
    best = _best_rrf(metrics, weighted) if weighted else None
    for label, (per_domain, seconds) in runs.items():
        if label in weighted:
            continue
        lines.append(_summary_row(label, per_domain, seconds, tasks, depths))
        if label == "hybrid" and best in weighted:
            per_domain, seconds = runs[best]
            lines.append(_summary_row(best, per_domain, seconds, tasks, depths))
    lines.append("")
    if weighted:
        lines += [_rrf_prose(metrics, weighted, best), ""]
    for mode, (per_domain, _) in runs.items():
        if mode in weighted:
            continue
        primary = at_depth(per_domain, TOOL_K)
        lines += [
            f"### {mode}",
            "",
            f"| domain | tasks | recall_file@{TOOL_K} | recall_region@{TOOL_K} | "
            f"MRR@{TOOL_K} |",
            "|---|---|---|---|---|",
            *[_row(domain, scored) for domain, scored in primary.items()],
            _row("**all**", [pair for scored in primary.values() for pair in scored]),
            "",
        ]

    hybrid = metrics.get("hybrid")
    if hybrid is not None:
        gate = hybrid[0] >= GATE
        lines.append(
            f"Gate 2 (recall_file@{TOOL_K} >= {GATE:.2f}): "
            f"**{'PASS' if gate else 'FAIL'}** ({hybrid[0]:.3f})."
        )
        if not gate:
            lines.append(
                "Hybrid is below the gate. Re-index once with a hosted higher-dim "
                "embedder, or record the plateau; do not run agents against retrieval "
                "you do not trust."
            )
        elif hybrid[1] < GATE:
            next_step = (
                "measured below" if "hybrid+rerank" in metrics else "worth measuring"
            )
            lines.append(
                f"File recall clears the gate but region recall does not "
                f"({hybrid[1]:.3f}); #15 (reranker) is {next_step}."
            )
        else:
            lines.append("Hybrid clears both file and region recall at the gate.")
        expected = [m for m in ("bm25", "dense", "hybrid") if m in metrics]
        deviations = []
        names = (f"recall_file@{TOOL_K}", f"recall_region@{TOOL_K}", f"MRR@{TOOL_K}")
        for left, right in zip(expected, expected[1:]):
            for name, low, high in zip(names, metrics[left], metrics[right]):
                if high < low:
                    deviations.append(f"{right} {name} {high:.3f} < {left} {low:.3f}")
        if deviations:
            lines.append(
                "Deviation from hybrid >= dense-only >= BM25: "
                + "; ".join(deviations)
                + "."
            )
        else:
            lines.append(
                "Ablation ordering holds on all three metrics: "
                "hybrid >= dense-only >= BM25."
            )

    if "hybrid+rerank" in metrics and hybrid is not None:
        base_run = runs["hybrid"][0]
        after_run = runs["hybrid+rerank"][0]
        depth_labels = [("the tool depth", TOOL_K)]
        if k != TOOL_K:
            depth_labels.append((f"top-{k}", k))
        lines.append("")
        tool_high = 0.0
        for index, (label, depth) in enumerate(depth_labels):
            base_at = at_depth(base_run, depth)
            after_at = at_depth(after_run, depth)
            n, delta, low, high = paired_delta(base_at, after_at)
            if index == 0:
                tool_high = high
            if low > 0:
                verdict = "The interval excludes zero: rerank improves file recall."
            elif high < 0:
                verdict = "The interval excludes zero: rerank reduces file recall."
            else:
                verdict = (
                    "The interval includes zero: the file-recall change is "
                    "not distinguishable from noise."
                )
            base_metrics = _overall(base_at)
            after_metrics = _overall(after_at)
            region_line = (
                f"recall_region@{depth} "
                f"{after_metrics[1] - base_metrics[1]:+.3f}; "
                f"MRR@{depth} {after_metrics[2] - base_metrics[2]:+.3f}."
            )
            if index == len(depth_labels) - 1:
                latency = (
                    f"{rerank_seconds:.1f}s over {rerank_calls} calls "
                    f"({1000 * rerank_seconds / n:.1f} ms/task)"
                )
                region_line += f" Score latency: {latency}."
            lines += [
                f"Rerank delta at {label}: recall_file@{depth} {delta:+.3f}, "
                f"95% CI [{low:+.3f}, {high:+.3f}] (paired bootstrap, n={n}, "
                f"10000 resamples). {verdict}",
                region_line,
            ]
        if split == "evolve":
            decision = "off by rule" if tool_high < 0 else "keep on"
            lines.append(
                "Rerank pin (issue #33 rule: keep on unless the evolve "
                "file-recall CI at the tool depth lies entirely below zero): "
                f"{decision}."
            )
        primary_rerank = _overall(at_depth(after_run, TOOL_K))
        if primary_rerank[0] >= GATE and primary_rerank[1] >= GATE:
            lines.append("Rerank clears both file and region recall at the gate.")
        elif primary_rerank[0] >= GATE:
            lines.append("Rerank clears file recall but not region recall at the gate.")
    lines.append("")
    lines.append(
        "Caveat: gold pages are mapped to lines through `<!-- pages a-b -->` markers; "
        "paged references to markdown without markers or unreadable files fall back "
        "to whole-document hits. A paged xlsx/csv reference is a row/record range "
        "when the index has the address columns; a paged xlsx reference names no "
        "sheet, so it matches the row in any sheet. An xlsx/csv reference without a "
        "range is excluded from recall_region."
    )
    excluded = _excluded([pair for scored in first.values() for pair in scored])
    if excluded:
        lines.append(
            f"recall_region excludes {excluded} task(s) without a scoreable region "
            f"(xlsx/csv references with no row range); recall_file includes them."
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        action="append",
        choices=MODES,
        help="repeatable; default bm25. dense/hybrid need build.py --embed",
    )
    parser.add_argument(
        "--domain", action="append", help="repeatable; default: every domain with tasks"
    )
    parser.add_argument(
        "--out", type=Path, help="write the markdown here, default stdout"
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="also run hybrid+rerank (needs scripts/serve_rerank.sh)",
    )
    parser.add_argument(
        "--split",
        choices=agora_split.SETS,
        default="evolve",
        help="frozen task split (default evolve); heldout is Phase 6 only",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=K,
        help=f"deepest depth (default {K}); the report also scores the tool's {TOOL_K}",
    )
    parser.add_argument(
        "--rrf-weights",
        action="append",
        type=_rrf_weights,
        metavar="BM25:DENSE",
        help="repeatable weighted RRF preset, e.g. 1:2; needs --mode hybrid",
    )
    args = parser.parse_args(argv)

    if args.k < TOOL_K:
        parser.error(f"--k must be at least {TOOL_K}, the tool's depth")
    modes = list(dict.fromkeys(args.mode or ("hybrid" if args.rerank else ["bm25"])))
    if args.rerank and "hybrid" not in modes:
        parser.error("--rerank needs the hybrid mode; add --mode hybrid")
    if args.rrf_weights and "hybrid" not in modes:
        parser.error("--rrf-weights needs the hybrid mode; add --mode hybrid")

    all_tasks = agora_tasks.load_tasks()
    split = agora_split.load_split()
    all_tasks = tasks_in_split(all_tasks, split, args.split)
    known = sorted({task.domain for task in all_tasks.values()})
    domains = args.domain or known
    unknown = [d for d in domains if d not in known]
    if unknown:
        parser.error(f"unknown domain(s): {', '.join(unknown)}")

    embedder = None
    if any(mode != "bm25" for mode in modes):
        from embed import EmbeddingGemma

        embedder = EmbeddingGemma()
        print(embedder.describe(), file=sys.stderr)
    reranker = TimedReranker(default_reranker()) if args.rerank else None
    if reranker is not None:
        print(reranker.reranker.describe(), file=sys.stderr)

    started = time.perf_counter()
    runs: dict[str, tuple[dict[str, list[tuple[int | None, int | None]]], float]] = {}
    for mode in modes:
        mode_started = time.perf_counter()
        per_domain = evaluate(
            domains, all_tasks, mode=mode, embedder=embedder, k=args.k
        )
        runs[mode] = (per_domain, time.perf_counter() - mode_started)
    if reranker is not None:
        mode_started = time.perf_counter()
        per_domain = evaluate(
            domains,
            all_tasks,
            mode="hybrid",
            embedder=embedder,
            reranker=reranker,
            k=args.k,
        )
        runs["hybrid+rerank"] = (per_domain, time.perf_counter() - mode_started)
    for weights in args.rrf_weights or ():
        mode_started = time.perf_counter()
        per_domain = evaluate(
            domains,
            all_tasks,
            mode="hybrid",
            embedder=embedder,
            k=args.k,
            weights=weights,
        )
        runs[_rrf_label(weights)] = (per_domain, time.perf_counter() - mode_started)
    elapsed = time.perf_counter() - started
    if len(runs) == 1:
        mode, (per_domain, _) = next(iter(runs.items()))
        markdown = report(per_domain, mode, elapsed, k=args.k, split=args.split)
    else:
        markdown = ablation_report(
            runs,
            elapsed,
            rerank_seconds=reranker.seconds if reranker else 0.0,
            rerank_calls=reranker.calls if reranker else 0,
            k=args.k,
            split=args.split,
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(markdown, end="")


if __name__ == "__main__":
    main()
