"""Knobs, declarative only. RRSI tunes these; no logic belongs here.

The prompt budget is in tokens. ``usage.prompt_tokens`` from the endpoint is
the primary count; chars are only the fallback for text the endpoint has not
seen yet. The old 4-chars/token budget was wrong for this corpus: the smoke
traces measure 2.3-2.6 chars/token, so a 4-chars/token estimate overshoots the
window.

``TEMPERATURE`` and ``CONTEXT_WINDOW`` read a run-wide override so the same
harness serves the local and cloud policies. The adapter forwards the policy
variables into the sandbox.
"""

import os

K = 5  # search_docs default hits per call. Ten hits double
# the tool result, so the default stays at 5; a caller
# that needs breadth asks for up to MAX_K.
MAX_K = 10  # search_docs hard cap, equal to Gate 2's top-10 and
# the reranker output. The tool spec advertises it.
MAX_TURNS = 150  # model calls per episode. The cloud 100-turn smoke took
# 308 s, so 150 (~8 min) fits the 7200 s task timeout.
# The local 100-turn H0 is recorded at 42cfea4; the
# longer timeout leaves room for an episode that reaches
# the 85% compaction trigger.
FINAL_TURNS = 11  # last calls of the episode: ten may use any tool
# (search, read, grep, python); the last call requires
# the answer tool through tool_choice. The tool list
# never changes, so the final phase does not invalidate
# the prompt cache.
FINAL_NUDGE = (
    "You have reached the final turns of this episode. You have "
    "{turns_left} model calls left, including this one. You may use "
    "search, read, grep or python for all but the last call. The last "
    "call accepts only the answer tool. Submit the value only. If you "
    "are not certain, submit your best supported value; do not guess "
    "one."
)
FINAL_ANSWER_NUDGE = (
    "This is the last final turn. Only the answer tool is "
    "accepted. Call it now with the final value only. If you are "
    "not certain, submit your best supported value; do not "
    "guess one."
)
# Agora's official setting is 1.0; the local and cloud runs use 0.6. cli.py
# passes this and MAX_TOKENS to the endpoint when it wraps the client.
TEMPERATURE = float(os.environ.get("AGORA_TEMPERATURE", "0.6"))
MAX_TOKENS = 12288  # 1024 cut the reasoning short; 4096 was never
# saturated, 8192 was fully spent on reasoning in hard turns (#50/#51/#53);
# 12288 adds room and fits two episodes in the KV cache at the 222,822
# trigger.
EMPTY_TURN_RETRIES = 3  # bounded consecutive re-prompts when an assistant
# turn has no content and no tool call, instead of ending the episode; the
# count resets after any reply with content or a tool call
EMPTY_TURN_NUDGE = (
    "Your last reply was empty. Call one tool now. "
    "If you have the final value, call answer."
)
REPEAT_WINDOW = 20  # recent calls kept for no-progress detection
REPEAT_NUDGE = (
    "Your last tool call returned the same result as before and "
    "added no new evidence. Do not repeat it; read notes.md and reuse "
    "what you already have, change the query or path, compute with "
    "python, or call answer if the value is ready."
)
IDENTICAL_RESULT_LIMIT = 5  # consecutive calls with the same result hash;
# at this run length the episode enters the forced final phase (#55).
NO_NEW_RESULT_LIMIT = 10  # consecutive calls whose result hash was already
# seen in the episode; a new result hash resets the streak (#55).

SNIPPET_CHARS = 1200  # ~300 tokens per search hit
READ_CHARS = 12000  # one read_file slice (two 6k slices)
GREP_HITS = 40  # total grep lines
GREP_PER_FILE = 3
PY_CHARS = 4000  # python stdout+stderr kept
PY_TIMEOUT = 60  # seconds

# Token budget for the prompt. The trigger keeps 15% of the window free for
# the completion and for estimation error. At the trigger, the older history is
# replaced by one summary and the newest KEEP_RECENT_TOKENS stay verbatim, the
# same split pi and OpenCode use. The window is per run: local vLLM serves
# 262144, a cloud model may be smaller, so never hardcode it in the harness.
CONTEXT_WINDOW = int(os.environ.get("AGORA_CONTEXT_WINDOW", "262144"))
CONTEXT_FRACTION = 0.85
CONTEXT_TOKENS = int(CONTEXT_WINDOW * CONTEXT_FRACTION)
KEEP_RECENT_TOKENS = 20000  # pi's default; 4-8 turns of this workload

# The summary is one call over the dropped history. Thinking stays on unless
# the effort knob below is set: pi forwards the session's thinking level to its
# summarization call. The cap covers reasoning plus the checkpoint, and a
# response that hits it is treated as a failed summary, because a truncated
# checkpoint is worse than none. 32768 keeps the summary input limit at
# CONTEXT_WINDOW - 32768 - 4096 = 225280; the worst base15 prompt is 205703
# tokens, 19577 below that limit. Lower it for a cloud model whose output
# limit is 8k.
SUMMARY_MAX_TOKENS = int(os.environ.get("AGORA_SUMMARY_MAX_TOKENS", "32768"))
# Summary reasoning effort: "" leaves the model default (0.9); "none" or "low"
# sends an override. Issue #52 replay on 16 base15 summary prompts: none 6/16
# success (median 559 s), low 15/16 (median 212 s), unset 6/16 (median 591 s).
SUMMARY_REASONING_EFFORT_DEFAULT = "low"
SUMMARY_REASONING_EFFORT = (
    os.environ.get("AGORA_SUMMARY_REASONING_EFFORT", SUMMARY_REASONING_EFFORT_DEFAULT)
    or None
)
NOTES_CHARS = 12000  # notes.md inserted verbatim into the summary input

# Fallback when the endpoint has not reported prompt_tokens yet. The smoke
# traces measure 2.3-2.6 chars/token; 4 was the old, unsafe estimate.
CHARS_PER_TOKEN = 2.5
