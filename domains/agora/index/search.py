"""The one retrieval path: BM25, dense KNN and RRF fusion over chunk ids.

Gate-2 evaluation (``evaluate.py``) and the agent's ``search_docs`` tool call
this module, so the retrieval the gate measures is the retrieval the harness
uses. Not evolvable, like the rest of index/: rewording the query would move
the gate without moving the agent.

The BM25 side needs no model. The dense side embeds the query with
EmbeddingGemma 2 (lazy import) and reads the 768d ``chunk_vectors`` table.
``k`` is a parameter because the tool picks its own depth; Gate 2 makes one
pass at 10 and reports the tool's default 5 first (issue #33).

An optional cross-encoder reranker takes the RRF top-50 down to ``k``. The
reranker is a separate GPU service (``rerank.py``), so this module stays
importable in the CPU sandbox and the fusion path is unchanged when it is off.
The tool-facing ``hybrid_search_ranked`` resolves the pinned reranker and, when
the service fails, returns the RRF order and records the fallback. Gate 2 calls
``hybrid_ranked`` directly and stays strict, so a dead service cannot make a
``hybrid+rerank`` report look like a clean reranked run.

The final result set is not just the top ``k``: at most ``PER_DOCUMENT`` chunks
come from one document, and a best rerank score below ``MIN_RERANK_SCORE``
returns nothing. The tool and Gate 2 share these rules, so the score is also
kept for the tool's confidence label.

The v5 index stores canonical numbers and adds a trigram table. BM25 requires
the rarest present word, requires every long number through an exact trigram
filter, and falls back to the legacy OR only when the bounded query returns
nothing. An older index raises ``RuntimeError`` and names the rebuild command.
"""

from __future__ import annotations

import re
import sqlite3
import time
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import build  # same directory: cjk_split and the sqlite-vec loader
import rerank  # same directory: the /score client (stdlib only)
import timing  # same directory: opt-in stage timers (stdlib only)

K = 10
DEPTH = 50  # candidates per ranker before fusion
RERANK_DEPTH = 50  # RRF candidates sent to the cross-encoder
RRF_K = 60  # the standard reciprocal-rank-fusion constant
PER_DOCUMENT = 2  # issue #31: at most two chunks per file, so the default five
# hits can cover three files when the corpus allows it
MIN_RERANK_SCORE = 0.005  # below this best score, return no hits. The score is
# a pair probability, not a calibrated "can answer"
# signal, so the cut only rejects the noise floor.
HIGH_RERANK_SCORE = 0.5  # high/low label boundary for the tool output
MAX_MATCH_TERMS = 32  # rarest term plus at most 31 OR-ed words
TRIGRAM_MIN_CHARS = 3  # FTS5 trigram indexes 3-character sequences
MAX_RESCUE_TERMS = 32  # bounded df-0 word group in one trigram expression
REBUILD_HINT = "rebuild the index with: python3 domains/agora/index/build.py --embed"
WORD = re.compile(r"[A-Za-z0-9]+(?:[.,][0-9]+)*")
CJK_RUN = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]+")
STOP = frozenset(
    "a an and are as at be been by can does do for from had has have how if in into "
    "is it its may not of on or that the their then there these this to was were "
    "what when where which who whose why will with".split()
)


@dataclass(frozen=True)
class Term:
    """One query token: a word, or a numeric literal with its canonical form."""

    text: str
    number: str | None = None  # build.canonical_number(text) when numeric


Hit = tuple[int, str, int, int]  # chunk_id, doc_path, line_start, line_end
Ranked = tuple[Hit, float | None]  # hit and rerank score; None when reranking is off

MAX_ERROR_CHARS = 300
RETRIEVAL_STATS: dict[str, object] = {
    "rerank_enabled": rerank.enabled(),
    "rerank_calls": 0,
    "rerank_fallbacks": 0,
    "rerank_fallback": False,
    "last_rerank_error": None,
}


def reset_retrieval_stats() -> None:
    """Start an episode with a closed circuit and empty counters."""
    RETRIEVAL_STATS.update(
        {
            "rerank_enabled": rerank.enabled(),
            "rerank_calls": 0,
            "rerank_fallbacks": 0,
            "rerank_fallback": False,
            "last_rerank_error": None,
        }
    )
    rerank.reset_breaker()
    timing.reset()


def retrieval_stats() -> dict:
    """A copy of the counters for the trajectory and the run log."""
    return dict(RETRIEVAL_STATS)


def timing_stats() -> dict[str, float]:
    """A copy of the index stage timings for the trajectory."""
    return timing.stats()


def _record_fallback(exc: Exception) -> None:
    message = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]
    RETRIEVAL_STATS["rerank_fallbacks"] = int(RETRIEVAL_STATS["rerank_fallbacks"]) + 1
    RETRIEVAL_STATS["rerank_fallback"] = True
    RETRIEVAL_STATS["last_rerank_error"] = message


def is_number(word: str) -> bool:
    """True when the whole token is a numeric literal (``build.NUMBER``)."""
    return build.NUMBER.fullmatch(word) is not None


def query_terms(text: str) -> tuple[tuple[Term, ...], tuple[str, ...]]:
    """(terms, CJK runs) in query order.

    Stopwords are dropped, duplicates removed, numeric literals canonicalized
    and de-duplicated by canonical value.
    """
    terms: dict[tuple[str, str], Term] = {}
    for word in WORD.findall(text.casefold()):
        if word in STOP:
            continue
        if is_number(word):
            number = build.canonical_number(word)
            terms.setdefault(("number", number), Term(word, number))
        else:
            terms.setdefault(("word", word), Term(word))
    return tuple(terms.values()), tuple(CJK_RUN.findall(text))


def match_expression(text: str) -> str:
    """Legacy FTS5 MATCH expression: every query term OR-ed, each quoted.

    This is the zero-hit fallback. ``4.2`` is one term, not ``4`` and ``2``.
    Stopwords are dropped because Agora questions are long prose; keeping the
    glue turns the ranking into noise.
    """
    terms, cjk = query_terms(text)
    parts = [f'"{term.text}"' for term in terms]
    parts += [f'cjk:"{build.cjk_split(run)}"' for run in cjk]
    return " OR ".join(parts)


def _number_phrase(number: str) -> str:
    return f'numbers:"{number}"'


def _or_group(items: Sequence[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return "(" + " OR ".join(items) + ")"


def document_frequencies(
    con: sqlite3.Connection, terms: Sequence[str]
) -> dict[str, int]:
    """Chunk count per term from ``chunks_vocab`` (0 when absent)."""
    unique = list(dict.fromkeys(terms))
    if not unique:
        return {}
    marks = ",".join("?" * len(unique))
    rows = con.execute(
        f"SELECT term, doc FROM chunks_vocab WHERE term IN ({marks})", unique
    ).fetchall()
    return {term: doc for term, doc in rows}


def numeric_filters(terms: Sequence[Term]) -> list[str]:
    """``numbers:"<canonical>"`` phrases for canonical numbers of 3+ characters."""
    return [
        _number_phrase(term.number)
        for term in terms
        if term.number is not None and len(term.number) >= TRIGRAM_MIN_CHARS
    ]


def short_number_filters(terms: Sequence[Term]) -> list[str]:
    """``numbers:"<canonical>"`` phrases for canonical numbers of 1–2 characters."""
    return [
        _number_phrase(term.number)
        for term in terms
        if term.number is not None and len(term.number) < TRIGRAM_MIN_CHARS
    ]


def rescue_terms(terms: Sequence[Term], df: dict[str, int]) -> list[str]:
    """The df-0 words of 3+ characters, capped, for the trigram rescue group."""
    return [
        term.text
        for term in terms
        if term.number is None
        and df.get(term.text, 0) == 0
        and len(term.text) >= TRIGRAM_MIN_CHARS
    ][:MAX_RESCUE_TERMS]


def bounded_expression(
    terms: Sequence[Term], cjk: Sequence[str], df: dict[str, int]
) -> str:
    """Rarest present word AND (the other words OR ...), plus short numbers.

    Words with ``df`` 0 match nothing in ``chunks_fts`` and stay out of a long
    query's main expression; ``bm25_chunks`` runs the trigram rescue when they
    exist, so a substring such as ``Speicher`` inside ``Batteriespeicher`` is
    still reachable. Long numbers are not here either: ``bm25_chunks`` requires
    them through the exact trigram filter. CJK phrases are OR-ed with the whole
    word clause, so a CJK-only chunk still matches when the query also has
    Latin words. Short numbers wrap the whole clause, so ``AND`` precedence
    cannot drop them from a CJK branch. ``<= 2`` words keep the OR shape, so a
    short query is not narrowed.
    """
    words = [term.text for term in terms if term.number is None]
    cjk_parts = [f'cjk:"{build.cjk_split(run)}"' for run in cjk]
    short = short_number_filters(terms)
    if len(words) > 2:
        present = [word for word in words if df.get(word, 0) > 0]
        ranked = sorted(present, key=lambda word: (df[word], -len(word)))[
            :MAX_MATCH_TERMS
        ]
        if ranked and len(ranked) > 1:
            tail = [f'"{word}"' for word in ranked[1:]]
            clause = f'"{ranked[0]}" AND {_or_group(tail)}'
        elif ranked:
            clause = f'"{ranked[0]}"'
        else:
            clause = ""
        if cjk_parts:
            clause = (
                f"({clause}) OR {_or_group(cjk_parts)}"
                if clause
                else _or_group(cjk_parts)
            )
    else:
        clause = _or_group([f'"{word}"' for word in words] + cjk_parts)
    if not clause:
        return " AND ".join(short)
    if short and " OR " in clause:
        clause = f"({clause})"
    return " AND ".join(short + [clause])


def trigram_expression(terms: Sequence[Term], df: dict[str, int]) -> str:
    """One all-required trigram MATCH expression for the rescue step.

    It starts from ``numeric_filters``, so every canonical number of 3+
    characters is ANDed. The df-0 words of 3+ characters form one OR group that
    is ANDed as an additional required term, at most ``MAX_RESCUE_TERMS`` words.
    Empty when neither exists.
    """
    parts = numeric_filters(terms)
    rescue = rescue_terms(terms, df)
    if rescue:
        parts.append("(" + " OR ".join(f'text:"{word}"' for word in rescue) + ")")
    return " AND ".join(parts)


def ensure_v5(con: sqlite3.Connection) -> None:
    """Fail clearly on an index older than chunker v5 (Q6 hard break)."""
    tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master")}
    columns = {row[1] for row in con.execute("PRAGMA table_info(chunks)")}
    row = (
        con.execute("SELECT value FROM meta WHERE key = 'chunker_version'").fetchone()
        if "meta" in tables
        else None
    )
    if (
        "chunks_trigram" not in tables
        or "chunks_vocab" not in tables
        or "numbers" not in columns
        or row is None
        or not row[0].isdigit()
        or int(row[0]) < 5
    ):
        raise RuntimeError(
            "this index is not chunker v5 (need the numbers column, the "
            f"trigram table and the vocabulary); {REBUILD_HINT}"
        )


def _fts_chunks(
    con: sqlite3.Connection,
    table: str,
    expression: str,
    k: int,
    filters: Sequence[str],
) -> list[Hit]:
    """MATCH one expression plus one exact trigram filter per long number."""
    where = [f"{table} MATCH ?"]
    params: list[object] = [expression]
    for phrase in filters:
        where.append(
            "c.chunk_id IN (SELECT rowid FROM chunks_trigram"
            " WHERE chunks_trigram MATCH ?)"
        )
        params.append(phrase)
    params.append(k)
    rows = con.execute(
        "SELECT c.chunk_id, c.doc_path, c.line_start, c.line_end"
        f" FROM {table} JOIN chunks c ON c.chunk_id = {table}.rowid"
        f" WHERE {' AND '.join(where)} ORDER BY bm25({table}) LIMIT ?",
        params,
    ).fetchall()
    return [(row[0], row[1], row[2], row[3]) for row in rows]


def trigram_chunks(
    con: sqlite3.Connection,
    expression: str,
    k: int,
    filters: Sequence[str] = (),
) -> list[Hit]:
    """Top-k ``chunks_trigram`` matches plus optional main-FTS filters.

    ``filters`` are short-number phrases (``numbers:"5"``) that the trigram
    table cannot index; each is required through ``chunks_fts``.
    """
    where = ["chunks_trigram MATCH ?"]
    params: list[object] = [expression]
    for phrase in filters:
        where.append(
            "c.chunk_id IN (SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?)"
        )
        params.append(phrase)
    params.append(k)
    rows = con.execute(
        "SELECT c.chunk_id, c.doc_path, c.line_start, c.line_end"
        " FROM chunks_trigram JOIN chunks c ON c.chunk_id = chunks_trigram.rowid"
        f" WHERE {' AND '.join(where)}"
        " ORDER BY bm25(chunks_trigram) LIMIT ?",
        params,
    ).fetchall()
    return [(row[0], row[1], row[2], row[3]) for row in rows]


def _merge_hits(primary: Sequence[Hit], extra: Sequence[Hit], k: int) -> list[Hit]:
    """Primary order first, then unseen extra hits, deduped by chunk id."""
    if k <= 0:
        return []
    seen: set[int] = set()
    merged: list[Hit] = []
    for hit in (*primary, *extra):
        if hit[0] in seen:
            continue
        seen.add(hit[0])
        merged.append(hit)
        if len(merged) == k:
            break
    return merged


def _rescue_merge(primary: Sequence[Hit], extra: Sequence[Hit], k: int) -> list[Hit]:
    """Keep the main order, but reserve one slot for the best rescue hit.

    A filled main list can reach ``k`` before the rescue hits. The df-0 term is
    part of the query, so one rescue hit must survive; it takes the last slot.
    """
    if k <= 0:
        return []
    if not extra:
        return list(primary[:k])
    merged = _merge_hits(primary, extra, k)
    rescue_ids = {hit[0] for hit in extra}
    if any(hit[0] in rescue_ids for hit in merged):
        return merged
    return [*merged[: k - 1], extra[0]]


def bm25_chunks(con: sqlite3.Connection, query: str, k: int = K) -> list[Hit]:
    """Top-k BM25 chunks: bounded rare-term query, exact numbers, trigram rescue."""
    timed = timing.enabled()
    started = time.monotonic() if timed else 0.0
    try:
        ensure_v5(con)
        terms, cjk = query_terms(query)
        if not terms and not cjk:
            return []
        df = document_frequencies(
            con, [term.text for term in terms if term.number is None]
        )
        expression = bounded_expression(terms, cjk, df)
        filters = numeric_filters(terms)
        short = short_number_filters(terms)
        rows = (
            _fts_chunks(con, "chunks_fts", expression, k, filters) if expression else []
        )
        if rescue_terms(terms, df) or not rows:
            trigram = trigram_expression(terms, df)
            if trigram:
                rows = _rescue_merge(rows, trigram_chunks(con, trigram, k, short), k)
        if not rows and not short:
            legacy = match_expression(query)
            if legacy:
                rows = _fts_chunks(con, "chunks_fts", legacy, k, [])
        return rows
    finally:
        if timed:
            timing.add("bm25_s", time.monotonic() - started)


def _chunk_hits(con: sqlite3.Connection, chunk_ids: Sequence[int]) -> list[Hit]:
    """Fetch chunk metadata in the given order, dropping missing ids."""
    if not chunk_ids:
        return []
    marks = ",".join("?" * len(chunk_ids))
    rows = con.execute(
        f"SELECT chunk_id, doc_path, line_start, line_end FROM chunks"
        f" WHERE chunk_id IN ({marks})",
        list(chunk_ids),
    ).fetchall()
    found = {row[0]: row[1:] for row in rows}
    return [(chunk_id, *found[chunk_id]) for chunk_id in chunk_ids if chunk_id in found]


def _chunk_texts(con: sqlite3.Connection, chunk_ids: Sequence[int]) -> list[str]:
    """The heading breadcrumb and text of every candidate, in the given order."""
    if not chunk_ids:
        return []
    marks = ",".join("?" * len(chunk_ids))
    rows = con.execute(
        f"SELECT chunk_id, heading_path, text FROM chunks WHERE chunk_id IN ({marks})",
        list(chunk_ids),
    ).fetchall()
    found = {row[0]: (row[1], row[2]) for row in rows}
    missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in found]
    if missing:
        raise RuntimeError(f"chunks missing from the index: {missing[:3]}")
    return [f"{found[chunk_id][0]}\n{found[chunk_id][1]}" for chunk_id in chunk_ids]


def dense_chunks(
    con: sqlite3.Connection, vector: Sequence[float], k: int = K
) -> list[Hit]:
    """Top-k cosine neighbours with ids, best first."""
    timed = timing.enabled()
    started = time.monotonic() if timed else 0.0
    try:
        from embed import DIMS

        if len(vector) != DIMS:
            raise ValueError(f"query vector has {len(vector)} dims, expected {DIMS}")
        build.load_vec(con)
        packed = array("f", (float(value) for value in vector)).tobytes()
        rows = con.execute(
            "SELECT chunk_id, distance FROM chunk_vectors"
            " WHERE embedding MATCH ? AND k = ? ORDER BY distance",
            (packed, k),
        ).fetchall()
        return _chunk_hits(con, [row[0] for row in rows])
    finally:
        if timed:
            timing.add("dense_s", time.monotonic() - started)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hit]],
    k: int = K,
    rrf_k: int = RRF_K,
    weights: Sequence[float] | None = None,
) -> list[Hit]:
    """Fuse ranked chunk lists with reciprocal rank fusion.

    score(d) = sum over lists of weight / (rrf_k + rank), 1-based. Ties break by
    the best rank in any list, then by chunk id so the result is deterministic.
    ``weights`` is in ``rankings`` order (BM25 first, dense second in
    ``hybrid_ranked``); ``None`` weights every list equally.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(f"got {len(weights)} weights for {len(rankings)} rankings")
    if any(not 0.0 <= weight < float("inf") for weight in weights):
        raise ValueError(f"weights must be finite and non-negative, got {weights}")
    if rankings and not sum(weights) > 0:
        raise ValueError("weights must not all be zero")
    scores: dict[int, float] = {}
    best: dict[int, int] = {}
    hits: dict[int, Hit] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, hit in enumerate(ranking, 1):
            chunk_id = hit[0]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (rrf_k + rank)
            best[chunk_id] = min(best.get(chunk_id, rank), rank)
            hits.setdefault(chunk_id, hit)
    order = sorted(
        scores, key=lambda chunk_id: (-scores[chunk_id], best[chunk_id], chunk_id)
    )
    return [hits[chunk_id] for chunk_id in order[:k]]


def _query_encoder() -> Callable[[str], Sequence[float]]:
    def encode(query: str):
        import embed

        return embed.encode_query(query)

    return encode


def confidence(score: float | None) -> str | None:
    """Coarse label for the tool; ``None`` when reranking is off."""
    if score is None:
        return None
    return "high" if score >= HIGH_RERANK_SCORE else "low"


def _diversify(
    ranked: Sequence[Ranked], k: int, per_document: int | None
) -> list[Ranked]:
    """Keep the best ``k`` hits with at most ``per_document`` per file.

    ``per_document`` is ``None`` to disable the cap. The input is already in
    rank order, so the first kept chunk of a file is its best one.
    """
    if per_document is None:
        return list(ranked[:k])
    if per_document < 1:
        raise ValueError(f"per_document must be positive or None, got {per_document}")
    kept: list[Ranked] = []
    counts: dict[str, int] = {}
    for hit, score in ranked:
        doc_path = hit[1]
        if counts.get(doc_path, 0) >= per_document:
            continue
        counts[doc_path] = counts.get(doc_path, 0) + 1
        kept.append((hit, score))
        if len(kept) == k:
            break
    return kept


def hybrid_ranked(
    con: sqlite3.Connection,
    query: str,
    vector: Sequence[float],
    k: int = K,
    depth: int = DEPTH,
    reranker: rerank.Reranker | None = None,
    per_document: int | None = PER_DOCUMENT,
    min_score: float | None = MIN_RERANK_SCORE,
    fallback_on_error: bool = False,
    *,
    weights: Sequence[float] | None = None,
) -> list[Ranked]:
    """BM25 top-``depth`` + dense top-``depth`` -> RRF -> ranked top-``k``.

    The RRF top-``RERANK_DEPTH`` is the candidate pool. With a ``reranker``,
    the cross-encoder rescores the pool, the best ``k`` in score order come
    back, and ties keep the RRF order. A best score below ``min_score`` returns
    no hits. ``per_document`` caps near-duplicate chunks from one file.

    Without a reranker, every score is ``None`` and ``min_score`` does not
    apply; the RRF order is the ranking. With ``fallback_on_error``, a failed
    reranker also returns the RRF order and records the fallback. The tool sets
    it; Gate 2 leaves it false so a dead service fails loudly.
    """
    fused = reciprocal_rank_fusion(
        [bm25_chunks(con, query, depth), dense_chunks(con, vector, depth)],
        RERANK_DEPTH,
        weights=weights,
    )
    if not fused:
        return []
    if reranker is None:
        ranked: list[Ranked] = [(hit, None) for hit in fused]
    else:
        try:
            scores = reranker.score(query, _chunk_texts(con, [hit[0] for hit in fused]))
        except Exception as exc:
            if not fallback_on_error:
                raise
            _record_fallback(exc)
            return _diversify([(hit, None) for hit in fused], k, per_document)
        ranked = sorted(zip(fused, scores), key=lambda item: -item[1])
        if min_score is not None and ranked[0][1] < min_score:
            return []
    return _diversify(ranked, k, per_document)


def hybrid_chunks(
    con: sqlite3.Connection,
    query: str,
    vector: Sequence[float],
    k: int = K,
    depth: int = DEPTH,
    reranker: rerank.Reranker | None = None,
    per_document: int | None = PER_DOCUMENT,
    min_score: float | None = MIN_RERANK_SCORE,
    *,
    weights: Sequence[float] | None = None,
) -> list[Hit]:
    """Hit-only form of ``hybrid_ranked`` for callers that do not need scores."""
    return [
        hit
        for hit, _ in hybrid_ranked(
            con,
            query,
            vector,
            k,
            depth,
            reranker,
            per_document,
            min_score,
            weights=weights,
        )
    ]


def default_reranker() -> rerank.VllmReranker:
    """The client for the configured service; no network I/O happens here."""
    return rerank.from_env()


def dense_search(
    con: sqlite3.Connection,
    query: str,
    k: int = K,
    *,
    encoder: Callable[[str], Sequence[float]] | None = None,
) -> list[tuple[str, int, int]]:
    """Dense-only path. The encoder defaults to the process-wide model."""
    vector = (encoder or _query_encoder())(query)
    return [
        (doc_path, line_start, line_end)
        for _, doc_path, line_start, line_end in dense_chunks(con, vector, k)
    ]


def hybrid_search(
    con: sqlite3.Connection,
    query: str,
    k: int = K,
    *,
    depth: int = DEPTH,
    encoder: Callable[[str], Sequence[float]] | None = None,
    reranker: rerank.Reranker | None = None,
    per_document: int | None = PER_DOCUMENT,
    min_score: float | None = MIN_RERANK_SCORE,
) -> list[tuple[str, int, int]]:
    """Hit-only path that resolves the pin and uses the RRF fallback."""
    return [
        (doc_path, line_start, line_end)
        for doc_path, line_start, line_end, _ in hybrid_search_ranked(
            con,
            query,
            k,
            depth=depth,
            encoder=encoder,
            reranker=reranker,
            per_document=per_document,
            min_score=min_score,
        )
    ]


def hybrid_search_ranked(
    con: sqlite3.Connection,
    query: str,
    k: int = K,
    *,
    depth: int = DEPTH,
    encoder: Callable[[str], Sequence[float]] | None = None,
    reranker: rerank.Reranker | None = None,
    per_document: int | None = PER_DOCUMENT,
    min_score: float | None = MIN_RERANK_SCORE,
) -> list[tuple[str, int, int, float | None]]:
    """Hybrid path with the rerank score kept for the tool's confidence label.

    The pinned switch is resolved here, not in the harness. A candidate that
    passes ``reranker=None`` therefore cannot disable it. A failed reranker
    returns the RRF order and increments the fallback counters.
    """
    if reranker is None:
        reranker = rerank.pinned_reranker()
    if reranker is not None:
        RETRIEVAL_STATS["rerank_calls"] = int(RETRIEVAL_STATS["rerank_calls"]) + 1
    vector = (encoder or _query_encoder())(query)
    return [
        (hit[1], hit[2], hit[3], score)
        for hit, score in hybrid_ranked(
            con,
            query,
            vector,
            k,
            depth,
            reranker=reranker,
            per_document=per_document,
            min_score=min_score,
            fallback_on_error=True,
        )
    ]


def search(
    con: sqlite3.Connection, query: str, k: int = K
) -> list[tuple[str, int, int]]:
    """BM25-only ``[(doc_path, line_start, line_end)]``, best first.

    Kept as the ablation baseline and as the fallback for tests that do not
    install the embedder.
    """
    return [
        (doc_path, line_start, line_end)
        for _, doc_path, line_start, line_end in bm25_chunks(con, query, k)
    ]
