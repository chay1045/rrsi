"""Opt-in stage timers for the Agora index, enabled by ``AGORA_TIMING=1``.

Counters are process-local sums in seconds per key. Callers gate on
``enabled()``; when the flag is not exactly ``"1"``, the default retrieval path
does not call ``add`` and stays unchanged. Stdlib only: the sandbox imports this
module without a model.
"""

from __future__ import annotations

import os

_STATS: dict[str, float] = {}


def enabled() -> bool:
    """True only when ``AGORA_TIMING`` is exactly ``"1"``."""
    return os.environ.get("AGORA_TIMING") == "1"


def add(key: str, seconds: float) -> None:
    """Accumulate ``seconds`` under ``key`` (callers check ``enabled()``)."""
    _STATS[key] = _STATS.get(key, 0.0) + float(seconds)


def stats() -> dict[str, float]:
    """A copy of the counters so callers cannot mutate them."""
    return dict(_STATS)


def reset() -> None:
    """Clear every counter."""
    _STATS.clear()
