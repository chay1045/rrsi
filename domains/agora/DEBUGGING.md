# Agora debug run

Use one failing task and one trial to inspect raw model replies. Do not change
policy knobs or `MAX_TOKENS`.

## Enable logs

Set `AGORA_LIVE=1` (and `AGORA_TIMING=1` for per-call timing) when you call the
episode runner or `scripts/bench_episode.py`. The adapter forwards both
variables to the sandbox. Both flags are off by default.

## Read the files

The episode output directory contains:

- `live.log`: compact text trace. Each `[live] REPLY` line shows `turn`,
  `elapsed`, `finish_reason`, `content`, `calls`, `usage` and
  `reasoning_tokens`.
- `live.jsonl`: the same events as JSON. `model_reply` events include
  `finish_reason`, `usage` and `reasoning_tokens` (`null` when the endpoint does
  not report reasoning token details).
- `trajectory.json`:
  - `diagnostics` is always written: model reply count, bounded
    `finish_reasons` counts, `last_finish_reason`, `length_replies`,
    `empty_replies`, `reasoning_tokens` and `reasoning_reported_calls`.
  - `timing.model.calls_detail` (only with `AGORA_TIMING=1`) has per-turn
    `finish_reason` and `reasoning_tokens` (`null` when not reported) plus the
    timing fields.
  - `timing.summary` (only with `AGORA_TIMING=1`) has summary call
    `finish_reasons`, `last_finish_reason`, `reasoning_tokens` and
    `reasoning_reported_calls`.
  - every `compactions` event records `summary_wall_s` and `failure_cause`
    (`length`/`timeout`/`empty`/`error`, `null` on success), even with
    `AGORA_TIMING=0`.

A `finish_reason` of `length` on an empty reply shows the model used the whole
completion budget (for example on reasoning).

## Safety

Reasoning text is never stored in `messages` or `trajectory.json`; only counts
and `finish_reason` are kept. `live.log` and `live.jsonl` can contain task
content and tool output. Do not commit live logs, `trajectory.json` or run
logs.
