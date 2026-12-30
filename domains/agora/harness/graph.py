"""LangGraph loop: agent -> tools -> agent, until ``answer`` or MAX_TURNS.

The model client is injected: ``client(messages, tool_specs, force=None)``
returns an OpenAI-style assistant dict (``content`` and ``tool_calls``), with an
optional ``usage`` key that is summed into the trajectory and never sent back to
the model. ``force`` is the request's ``tool_choice``: None, ``"required"`` or a
tool name. Tests pass a scripted callable; cli.py passes one that wraps the
OpenAI client.

History is append-only until ``policy.CONTEXT_TOKENS``: the prompt cache then
matches the previous request except for the newest turn. At the budget,
``context`` replaces the older part with one summary and keeps
``policy.KEEP_RECENT_TOKENS`` verbatim. The summary is an injected callable, so
the graph stays model- and endpoint-agnostic; ``notes`` reads notes.md for the
summary input.

The last ``policy.FINAL_TURNS`` calls form a bounded final phase. The first
``policy.FINAL_TURNS - 1`` calls may use any tool; the last call accepts only
``answer``. The tool list never changes, because the template renders it before
the first message: a changed list would invalidate the whole prefix. The phase
is enforced with ``tool_choice`` and one nudge that states the calls left.

Repeat detection keys on evidence, not arguments. A call is a repeat only when
the same call returned the same result and no call in between returned a
different result. The repeat nudge is sent once per call key and is not stored
in the history, so later turns do not replay it. A no-progress streak forces
the final phase: ``policy.IDENTICAL_RESULT_LIMIT`` consecutive calls with the
same result hash or ``policy.NO_NEW_RESULT_LIMIT`` consecutive calls whose
result hash was already seen set ``forced_final``. A new result hash resets
``no_new_result_streak`` and restarts ``identical_streak`` at 1, and the
episode stays bounded by ``policy.MAX_TURNS``.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import TypedDict

from langgraph.graph import END, StateGraph

from . import context, policy, prompts, tools


class State(TypedDict, total=False):
    messages: list[dict]
    task: str
    turns: int
    empty_retries: int
    final_nudged: bool
    recent_calls: list[dict]
    repeat_nudged: str | None
    last_result: str | None
    identical_streak: int
    no_new_result_streak: int
    seen_results: list[str]
    forced_final: bool
    answer: str
    answered: bool
    usage: dict
    anchor: dict | None
    compactions: list[dict]
    summary_usage: dict
    token_drift: list[dict]


def _tool_message(call: dict, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call.get("id") or "", "content": content}


def _call_key(name: str, arguments: str | None) -> str:
    """Canonical ``name + arguments`` key for repeat detection.

    Argument order and the provider's whitespace-padded keys are normalized so
    the same call hashes the same way across turns. Invalid JSON is kept as
    text: the call still failed identically, so it still counts as a repeat.
    """
    try:
        args = json.loads(arguments or "{}")
    except (TypeError, ValueError):
        args = str(arguments or "")
    if isinstance(args, dict):
        args = {str(key).strip(): value for key, value in args.items()}
    return json.dumps(
        [name, args], sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _result_hash(output: str) -> str:
    """Stable digest of one tool result for no-progress detection."""
    return hashlib.sha256(output.encode("utf-8", "replace")).hexdigest()


def _no_progress_nudge(state: State) -> str | None:
    """The nudge when the latest call returns evidence already seen.

    The latest call must match an earlier call with the same normalized key and
    the same result hash. A different result between the two occurrences is new
    evidence, so it resets the loop: a search after a read is allowed. The same
    key is nudged once, so an ignored nudge does not grow the prompt every turn.
    """
    recent = state.get("recent_calls") or []
    if len(recent) < 2:
        return None
    latest = recent[-1]
    previous = None
    for index in range(len(recent) - 2, -1, -1):
        record = recent[index]
        if record.get("key") == latest.get("key") and record.get(
            "result"
        ) == latest.get("result"):
            previous = index
            break
    if previous is None:
        return None
    if any(
        record.get("result") != latest.get("result")
        for record in recent[previous + 1 : -1]
    ):
        return None
    if state.get("repeat_nudged") == latest.get("key"):
        return None
    return policy.REPEAT_NUDGE


def _record_result(progress: dict, result_hash: str) -> dict:
    """Streak update for one non-answer tool result."""
    seen = list(progress.get("seen_results") or [])
    last = progress.get("last_result")
    identical = (
        int(progress.get("identical_streak") or 0) + 1 if last == result_hash else 1
    )
    if result_hash in seen:
        no_new = int(progress.get("no_new_result_streak") or 0) + 1
    else:
        no_new = 0
        seen.append(result_hash)
    update = {
        "last_result": result_hash,
        "identical_streak": identical,
        "no_new_result_streak": no_new,
        "seen_results": seen,
    }
    if (
        identical >= policy.IDENTICAL_RESULT_LIMIT
        or no_new >= policy.NO_NEW_RESULT_LIMIT
    ):
        update["forced_final"] = True
    return update


def _empty_reply(message: dict) -> bool:
    """A reply with no content and no tool call cannot advance the episode."""
    return (
        not message.get("tool_calls") and not str(message.get("content") or "").strip()
    )


def sum_usage(target: dict, usage: dict | None) -> dict:
    """Add one usage report to ``target``; keep the nested cache count flat."""
    for key, value in (usage or {}).items():
        if isinstance(value, (int, float)):
            target[key] = target.get(key, 0) + value
        elif key == "prompt_tokens_details" and isinstance(value, dict):
            cached = value.get("cached_tokens")
            if isinstance(cached, (int, float)):
                target["cached_tokens"] = target.get("cached_tokens", 0) + cached
    return target


def _add_usage(usage: dict, reply: dict) -> dict:
    return sum_usage(dict(usage or {}), reply.pop("usage", None))


def _summary_failure_cause(exc: Exception) -> str:
    """Machine-readable cause for a failed summary; no client import."""
    if (
        isinstance(exc, TimeoutError)
        or "Timeout" in type(exc).__name__
        or getattr(exc, "status_code", None) == 504
    ):
        return "timeout"
    return "error"


def _exact_tokens(
    count, messages: list[dict], specs: list[dict] | None = None
) -> int | None:
    """The injected exact counter, or None when it is absent or fails."""
    if count is None:
        return None
    try:
        tokens = count(messages, specs)
    except Exception:  # a counter failure must not end the episode
        return None
    if isinstance(tokens, int) and tokens > 0:
        return tokens
    return None


def _anchor(messages: list[dict], specs: list[dict], usage: dict | None) -> dict | None:
    """The exact prompt size the endpoint just measured, with its char count."""
    tokens = (usage or {}).get("prompt_tokens")
    if not isinstance(tokens, (int, float)) or tokens <= 0:
        return None
    return {"chars": context.total_chars(messages, specs), "tokens": int(tokens)}


def _final_phase(state: State) -> bool:
    """The bounded last turns, or the forced final phase after no progress."""
    if state.get("forced_final"):
        return True
    return (
        policy.FINAL_TURNS > 0
        and state["turns"] >= policy.MAX_TURNS - policy.FINAL_TURNS
    )


def build(
    client=None,
    ctx: tools.Context | None = None,
    summarize=None,
    notes=None,
    count=None,
):
    """Compile the graph. ``client`` is only needed when it is invoked.

    ``summarize(request) -> {"content": str, "usage": dict, "truncated": bool}``
    is optional. Without it, the older part is dropped deterministically when
    the budget is crossed, so tests and offline runs never need an endpoint.
    ``notes`` is an optional callable that returns notes.md for the summary.
    ``count(messages, specs) -> int | None`` is an optional exact prompt counter.
    When it returns None, the chars estimate is the fallback.

    ``run()`` sets the recursion limit to match MAX_TURNS; a direct ``invoke``
    keeps LangGraph's default and would stop after ~12 turns.
    """

    def _maybe_compact(
        state: State, messages: list[dict], specs: list[dict]
    ) -> tuple[list[dict], dict, int | None]:
        """Replace the older part with a summary when the prompt is over budget."""
        anchor = state.get("anchor")
        counted = _exact_tokens(count, messages, specs)
        before = (
            counted
            if counted is not None
            else context.estimate(messages, specs, anchor)
        )
        if before <= policy.CONTEXT_TOKENS:
            return messages, {}, counted
        cut = context.cut_point(
            messages, policy.KEEP_RECENT_TOKENS, context.chars_per_token(anchor)
        )
        if cut is None:
            return messages, {}, counted
        head, older, tail = context.split(messages, cut)
        if not older:
            return messages, {}, counted
        event = {
            "turn": state["turns"] + 1,
            "before_tokens": before,
            "before_exact": counted is not None,
            "dropped_messages": len(older),
        }
        update: dict = {}
        text, summary_usage, error = "", {}, None
        failure_cause: str | None = None
        summary_wall_s = 0.0
        if summarize is None:
            error = "summary unavailable"
            failure_cause = "error"
        else:
            try:
                task = state.get("task") or str(
                    (messages[1] if len(messages) > 1 else {}).get("content") or ""
                )
                previous = context.previous_summary(older)
                body = [message for message in older if not context.is_summary(message)]
                notes_text = notes() if notes is not None else None
                # The summary request must itself fit: its exact prompt plus
                # the output cap and the 4k-token template reserve. A turn that
                # adds several large tool results can overshoot the agent
                # trigger, so drop the oldest blocks from the summary input if
                # needed. The dropped turns are recorded; the previous summary
                # still covers them when one exists.
                token_limit = policy.CONTEXT_WINDOW - policy.SUMMARY_MAX_TOKENS - 4096
                # The chars path has a different mix from the agent prompt, so
                # keep a 10% margin. Overrunning this would reject the one call
                # that is supposed to save the episode.
                char_limit = int(token_limit * context.chars_per_token(anchor) * 0.9)
                dropped = 0
                summary_tokens = None
                summary_exact = False
                while True:
                    request = context.summary_request(
                        task, context.render_transcript(body), previous, notes_text
                    )
                    summary_tokens = _exact_tokens(
                        count, context.summary_messages(request)
                    )
                    summary_exact = summary_tokens is not None
                    over = (
                        summary_tokens > token_limit
                        if summary_exact
                        else len(request) > char_limit
                    )
                    if not over or not body:
                        break
                    trimmed = context.drop_oldest_block(body)
                    if len(trimmed) == len(body):
                        break
                    dropped += len(body) - len(trimmed)
                    body = trimmed
                event["dropped_unsummarized"] = dropped
                event["summary_prompt_tokens"] = summary_tokens
                event["summary_exact"] = summary_exact
                started = time.monotonic()
                try:
                    result = summarize(request)
                finally:
                    summary_wall_s = round(time.monotonic() - started, 3)
                if isinstance(result, str):
                    result = {"content": result}
                result = result or {}
                text = str(result.get("content") or "").strip()
                summary_usage = dict(result.get("usage") or {})
                if result.get("truncated"):
                    error = "summary reached the output limit"
                    failure_cause = "length"
                elif not text:
                    error = "summary was empty"
                    failure_cause = "empty"
            except Exception as exc:  # a failed summary must not end the episode
                error = f"{type(exc).__name__}: {exc}"
                failure_cause = _summary_failure_cause(exc)
        event["summary_wall_s"] = summary_wall_s
        event["failure_cause"] = failure_cause
        if error:
            messages = context.without_older(messages, cut)
            event["fallback"] = True
            event["error"] = error
        else:
            messages = head + [context.summary_message(text)] + tail
            event["summary_chars"] = len(text)
            event["summary"] = text
            event["fallback"] = False
        after = _exact_tokens(count, messages, specs)
        event["after_tokens"] = (
            after if after is not None else context.estimate(messages, specs, None)
        )
        event["after_exact"] = after is not None
        update["anchor"] = None
        update["compactions"] = list(state.get("compactions") or []) + [event]
        if summary_usage:
            update["summary_usage"] = sum_usage(
                dict(state.get("summary_usage") or {}), summary_usage
            )
        return messages, update, after

    def agent(state: State) -> dict:
        if client is None:
            raise RuntimeError("graph.build() needs client=<callable> to run")
        messages = state["messages"]
        specs = tools.SPECS
        update: dict = {"turns": state["turns"] + 1}
        nudge = None
        ephemeral = None
        force = None
        if _final_phase(state):
            # The final phase: the turn deadline or a forced no-progress streak.
            if state["turns"] >= policy.MAX_TURNS - 1:
                # The last allowed call: commit. The tool list stays the same;
                # tool_choice is what revokes every route except answer.
                force = "answer"
                nudge = policy.FINAL_ANSWER_NUDGE
            else:
                # Earlier final calls: any tool is available. The last call is
                # the only one that must answer.
                force = "required"
                if not state.get("final_nudged"):
                    nudge = policy.FINAL_NUDGE.format(
                        turns_left=policy.MAX_TURNS - state["turns"]
                    )
                    update["final_nudged"] = True
        else:
            repeat = _no_progress_nudge(state)
            if repeat:
                # The repeat nudge is ephemeral: the client sees it once, but
                # it never enters the transcript and is not replayed.
                ephemeral = repeat
                update["repeat_nudged"] = state["recent_calls"][-1].get("key")
        if nudge:
            messages = messages + [{"role": "user", "content": nudge}]
        messages, compacted, predicted = _maybe_compact(state, messages, specs)
        update.update(compacted)
        request = messages
        if ephemeral:
            request = request + [{"role": "user", "content": ephemeral}]
            if predicted is not None:
                counted = _exact_tokens(count, request, specs)
                if counted is not None:
                    predicted = counted
        reply = dict(client(request, specs, force=force))
        update["messages"] = messages + [reply]
        if not _empty_reply(reply):
            # A productive reply ends the consecutive empty run.
            update["empty_retries"] = 0
        usage = reply.get("usage")
        anchor = _anchor(request, specs, usage)
        if anchor:
            update["anchor"] = anchor
        if isinstance(usage, dict):
            actual = usage.get("prompt_tokens")
            if (
                predicted is not None
                and isinstance(actual, (int, float))
                and actual > 0
            ):
                update["token_drift"] = list(state.get("token_drift") or []) + [
                    {
                        "turn": update["turns"],
                        "predicted": predicted,
                        "actual": int(actual),
                        "ratio": round(abs(predicted - actual) / actual, 5),
                    }
                ]
        if usage:
            update["usage"] = _add_usage(state.get("usage"), reply)
        return update

    def act(state: State) -> dict:
        call_message = state["messages"][-1]
        results = []
        answer = state.get("answer")
        recent = list(state.get("recent_calls") or [])
        progress = {
            "last_result": state.get("last_result"),
            "identical_streak": state.get("identical_streak", 0),
            "no_new_result_streak": state.get("no_new_result_streak", 0),
            "seen_results": list(state.get("seen_results") or []),
            "forced_final": bool(state.get("forced_final")),
        }
        for call in call_message.get("tool_calls") or []:
            name = call["function"]["name"]
            arguments = call["function"].get("arguments")
            try:
                args = json.loads(arguments or "{}")
                if isinstance(args, dict):
                    # Some providers leak whitespace into argument keys, e.g.
                    # ``" path"``. The tool names are fixed, so normalize keys
                    # before dispatch instead of failing on the keyword.
                    args = {str(key).strip(): value for key, value in args.items()}
                if name == "answer":
                    answer = str(args.get("value") or "").strip()
                    output = "episode finished"
                else:
                    if ctx is None:
                        raise RuntimeError("graph.build() needs ctx=<Context> to run")
                    output = tools.dispatch(name, args, ctx)
            except Exception as exc:  # a tool bug is evidence, not a crash
                output = f"error: {type(exc).__name__}: {exc}"
            result_hash = _result_hash(str(output))
            recent.append({"key": _call_key(name, arguments), "result": result_hash})
            if name != "answer":
                progress.update(_record_result(progress, result_hash))
            results.append(_tool_message(call, str(output)))
        update: dict = {
            "messages": state["messages"] + results,
            "recent_calls": recent[-policy.REPEAT_WINDOW :],
        }
        update.update(progress)
        if answer is not None:
            update["answer"] = answer
        return update

    def nudge(state: State) -> dict:
        # A reasoning model can spend its whole completion budget and return no
        # content and no call. One bounded re-prompt keeps the episode alive.
        return {
            "messages": state["messages"]
            + [{"role": "user", "content": policy.EMPTY_TURN_NUDGE}],
            "empty_retries": state.get("empty_retries", 0) + 1,
        }

    def after_agent(state: State) -> str:
        last = state["messages"][-1]
        # The cap is enforced in after_tools, so the last call still gets its
        # result: a trace that ends on an unanswered call says nothing.
        if last.get("tool_calls"):
            return "tools"
        if (
            not _empty_reply(last)
            or state["turns"] >= policy.MAX_TURNS
            or state.get("empty_retries", 0) >= policy.EMPTY_TURN_RETRIES
        ):
            return END
        return "nudge"

    def after_tools(state: State) -> str:
        if state.get("answer") is not None:
            return END
        if state["turns"] >= policy.MAX_TURNS:
            return END
        return "agent"

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", act)
    graph.add_node("nudge", nudge)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", after_agent, ["tools", "nudge", END])
    graph.add_conditional_edges("tools", after_tools, ["agent", END])
    graph.add_edge("nudge", "agent")
    return graph.compile()


def run(
    task: str, client, ctx: tools.Context, summarize=None, notes=None, count=None
) -> dict:
    """One episode. ``answered`` is true only after the ``answer`` tool call.

    Assistant text is evidence, not a submission. The old fallback wrote the
    last assistant text (or ``"UNKNOWN"``) as the answer, so a turn-limit stop
    looked like a completed trial.
    """
    state = build(client, ctx, summarize, notes, count).invoke(
        {
            "messages": [
                {"role": "system", "content": prompts.SYSTEM},
                {"role": "user", "content": task},
            ],
            "task": task,
            "turns": 0,
            "empty_retries": 0,
            "recent_calls": [],
            "repeat_nudged": None,
            "last_result": None,
            "identical_streak": 0,
            "no_new_result_streak": 0,
            "seen_results": [],
            "forced_final": False,
            "anchor": None,
            "compactions": [],
            "summary_usage": {},
            "token_drift": [],
        },
        {"recursion_limit": 2 * policy.MAX_TURNS + 5},
    )
    state["answered"] = state.get("answer") is not None
    return state
