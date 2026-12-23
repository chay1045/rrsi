"""Issue #06: the single-task runner, with no model and no network.

    python3 -m pytest -q tests/test_cli.py

A scripted client is the same callable the graph takes: ``(messages, specs) ->
message``. Token usage is per reply and must add up to the endpoint's report.
"""

import json
import os
import subprocess

import pytest
import sys
from pathlib import Path

AGORA = Path(__file__).resolve().parents[1] / "domains" / "agora"
sys.path.insert(0, str(AGORA))

import cli  # noqa: E402

TASK = cli.tasks.Task(
    "Finance & Economics", "q_0001", "what is the margin?", "10.37 pp", []
)
CTX = cli.tools.Context(domain=TASK.domain, data_dir=AGORA, index_dir=AGORA)


def call(name, args, call_id="c1"):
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


def scripted(*replies):
    pending = list(replies)

    def client(messages, specs, force=None):
        return dict(pending.pop(0))

    return client


def test_writes_both_files_and_sums_usage(tmp_path):
    replies = [
        {**call("search_docs", {"query": "margin"}), "usage": {"total_tokens": 7}},
        {**call("answer", {"value": "10.37 pp"}, "c2"), "usage": {"total_tokens": 5}},
    ]
    trajectory = cli.run_task(
        TASK, tmp_path, trial=2, client=scripted(*replies), ctx=CTX
    )

    on_disk = json.loads((tmp_path / "trajectory.json").read_text())
    assert on_disk == trajectory
    assert (tmp_path / "answer.txt").read_text() == "10.37 pp\n"
    assert trajectory["status"] == "ok" and trajectory["error"] is None
    assert trajectory["trial"] == 2
    assert trajectory["turns"] == 2
    assert trajectory["usage"]["total_tokens"] == 12  # 7 + 5, as reported
    assert trajectory["retrieval"]["rerank_calls"] == 0
    assert trajectory["retrieval"]["rerank_fallbacks"] == 0
    assert [c["name"] for c in trajectory["tool_calls"]] == ["search_docs", "answer"]
    assert trajectory["tool_calls"][1]["output"] == "episode finished"
    assert [m["role"] for m in trajectory["messages"]][:2] == ["system", "user"]


def test_usage_reaches_the_graph_and_stays_out_of_messages(tmp_path, monkeypatch):
    seen = {}

    def fake_run(task, client, ctx, summarize=None, notes=None, count=None):
        reply = client([{"role": "user", "content": "q"}], [], force=None)
        seen["reply"] = reply
        seen["count"] = count
        return {
            "messages": [reply],
            "turns": 1,
            "answer": "10.37 pp",
            "usage": {"total_tokens": 5, "cached_tokens": 2},
            "compactions": [],
            "summary_usage": {},
            "token_drift": [{"turn": 1, "predicted": 1, "actual": 1, "ratio": 0.0}],
        }

    monkeypatch.setattr(cli.graph, "run", fake_run)

    def marker(messages, specs=None):
        return 1

    trajectory = cli.run_task(
        TASK,
        tmp_path,
        ctx=CTX,
        count=marker,
        client=scripted(
            {
                **call("answer", {"value": "10.37 pp"}),
                "usage": {
                    "total_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 2},
                },
            }
        ),
    )

    assert seen["reply"]["usage"]["total_tokens"] == 5
    assert seen["count"] is marker
    assert trajectory["usage"] == {"total_tokens": 5, "cached_tokens": 2}
    assert trajectory["token_drift"] == [
        {"turn": 1, "predicted": 1, "actual": 1, "ratio": 0.0}
    ]
    assert all("usage" not in message for message in trajectory["messages"])


def test_tokenize_url_strips_the_v1_prefix():
    assert cli._tokenize_url("http://127.0.0.1:8000/v1") == (
        "http://127.0.0.1:8000/tokenize"
    )
    assert cli._tokenize_url("http://127.0.0.1:8000/v1/") == (
        "http://127.0.0.1:8000/tokenize"
    )
    assert cli._tokenize_url("http://127.0.0.1:8000") == (
        "http://127.0.0.1:8000/tokenize"
    )


def test_token_counter_posts_the_chat_prompt(monkeypatch):
    seen = {}

    def fake_post(url, body):
        seen.update(url=url, body=body)
        return {"count": 321}

    monkeypatch.setattr(cli, "_post_json", fake_post)
    messages = [{"role": "user", "content": "q"}]
    specs = [{"type": "function", "function": {"name": "grep"}}]

    count = cli._token_counter("http://box:8000/v1", "inkling")

    assert count(messages, specs) == 321
    assert seen == {
        "url": "http://box:8000/tokenize",
        "body": {
            "model": "inkling",
            "messages": messages,
            "add_generation_prompt": True,
            "tools": specs,
        },
    }


def test_token_counter_normalizes_none_assistant_content(monkeypatch):
    seen = {}

    def fake_post(url, body):
        seen["body"] = body
        return {"count": 12}

    monkeypatch.setattr(cli, "_post_json", fake_post)
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "grep", "arguments": "{}"},
                }
            ],
        }
    ]

    assert cli._token_counter("http://box:8000/v1", "inkling")(messages) == 12
    # vLLM's /tokenize drops a None-content tool call; "" matches the chat route.
    assert seen["body"]["messages"][0]["content"] == ""
    assert messages[0]["content"] is None

    # A plain empty assistant message is not a tool call: leave it as None.
    cli._token_counter("http://box:8000/v1", "inkling")(
        [{"role": "assistant", "content": None}]
    )
    assert seen["body"]["messages"][0]["content"] is None


def test_token_counter_disables_after_one_failure(monkeypatch, capsys):
    calls = []

    def fake_post(url, body):
        calls.append(url)
        raise OSError("no /tokenize")

    monkeypatch.setattr(cli, "_post_json", fake_post)
    count = cli._token_counter("http://box:8000/v1", "inkling")

    assert count([{"role": "user", "content": "q"}]) is None
    assert count([{"role": "user", "content": "q"}]) is None
    assert len(calls) == 1
    assert "chars fallback" in capsys.readouterr().err


def test_existing_answer_is_skipped(tmp_path):
    (tmp_path / "trajectory.json").write_text(
        json.dumps({"status": "ok", "answered": True})
    )
    (tmp_path / "answer.txt").write_text("10.37 pp\n")

    def never(messages, specs):
        raise AssertionError("the model must not be called on a finished task")

    trajectory = cli.run_task(TASK, tmp_path, client=never, ctx=CTX)
    assert trajectory["status"] == "skipped"


def test_legacy_real_answer_is_skipped(tmp_path):
    (tmp_path / "trajectory.json").write_text(json.dumps({"status": "ok"}))
    (tmp_path / "answer.txt").write_text("10.37 pp\n")

    def never(messages, specs):
        raise AssertionError("the model must not be called on a finished task")

    trajectory = cli.run_task(TASK, tmp_path, client=never, ctx=CTX)
    assert trajectory["status"] == "skipped"


def test_legacy_unknown_answer_is_retried(tmp_path):
    (tmp_path / "trajectory.json").write_text(json.dumps({"status": "ok"}))
    (tmp_path / "answer.txt").write_text("UNKNOWN\n")
    client = scripted(call("answer", {"value": "10.37 pp"}))

    trajectory = cli.run_task(TASK, tmp_path, client=client, ctx=CTX)

    assert trajectory["answered"] is True
    assert trajectory["stop_reason"] == "answer"
    assert (tmp_path / "answer.txt").read_text() == "10.37 pp\n"


def test_failure_writes_partial_trajectory_and_exits_nonzero(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "tasks").mkdir(parents=True)
    (data / "tasks" / "Finance.jsonl").write_text(
        json.dumps(
            {
                "id": TASK.qid,
                "domain": TASK.domain,
                "query": TASK.query,
                "answer": TASK.gold,
            }
        )
        + "\n"
    )
    monkeypatch.setattr(cli.tasks, "TASKS_DIR", data / "tasks")

    replies = scripted(
        {**call("grep", {"pattern": "margin"}), "usage": {"total_tokens": 4}}
    )
    calls = []

    def flaky(messages, specs, force=None):
        calls.append(messages)
        if len(calls) > 1:
            raise ConnectionError("endpoint down")
        return replies(messages, specs)

    monkeypatch.setattr(cli, "_client", lambda: flaky)
    out = tmp_path / "out"

    assert cli.main(["--task", TASK.id, "--out", str(out)]) == 1
    trajectory = json.loads((out / "trajectory.json").read_text())
    assert trajectory["status"] == "error"
    assert trajectory["answered"] is False
    assert trajectory["infra_error"] == "ConnectionError"
    assert trajectory["stop_reason"] == "error"
    assert trajectory["answer"] == "UNKNOWN"
    assert "endpoint down" in trajectory["error"]
    assert trajectory["turns"] == 1
    assert trajectory["usage"]["total_tokens"] == 4
    assert trajectory["messages"][-1]["role"] == "tool"  # the grep result
    assert not (out / "answer.txt").exists()


def test_compaction_does_not_shorten_the_trajectory(tmp_path, monkeypatch):
    # The harness replaces older turns with a summary in its own state. The
    # trajectory must still hold the whole episode, or the analyst reading it
    # never sees the loop that burned the tokens.
    monkeypatch.setattr(cli.policy, "MAX_TURNS", 6)
    monkeypatch.setattr(cli.policy, "FINAL_TURNS", 0)
    monkeypatch.setattr(cli.policy, "CONTEXT_TOKENS", 3000)
    monkeypatch.setattr(cli.policy, "KEEP_RECENT_TOKENS", 400)
    monkeypatch.setattr(cli.policy, "CHARS_PER_TOKEN", 1.0)
    monkeypatch.setattr(
        cli.tools,
        "SPECS",
        [
            {
                "type": "function",
                "function": {"name": "grep", "description": "", "parameters": {}},
            }
        ],
    )
    monkeypatch.setattr(cli.tools, "dispatch", lambda name, args, ctx: "x" * 900)

    requests = []

    def summarize(request):
        requests.append(request)
        return {
            "content": "## Objective\n- q\n\n## Evidence\n- x",
            "usage": {"total_tokens": 3},
        }

    replies = [
        {**call("grep", {"pattern": "m"}, f"c{i}"), "usage": {"total_tokens": 1}}
        for i in range(4)
    ]
    replies.append(
        {**call("answer", {"value": "10.37 pp"}, "c9"), "usage": {"total_tokens": 1}}
    )
    trajectory = cli.run_task(
        TASK,
        tmp_path,
        client=scripted(*replies),
        ctx=CTX,
        summarize=summarize,
        notes=lambda: "notes evidence",
    )

    assert trajectory["turns"] == 5
    assert trajectory["compactions"]
    assert "notes evidence" in requests[0]
    assert [c["name"] for c in trajectory["tool_calls"]] == ["grep"] * 4 + ["answer"]
    assert [len(c["output"]) for c in trajectory["tool_calls"]] == [900] * 4 + [16]
    assert [m["role"] for m in trajectory["messages"]].count("tool") == 5
    assert trajectory["usage"]["total_tokens"] == 5 + 3 * len(trajectory["compactions"])
    for event in trajectory["compactions"]:
        assert isinstance(event["summary_wall_s"], float)
        assert event["summary_wall_s"] >= 0.0
        assert event["failure_cause"] is None
    assert (tmp_path / "answer.txt").read_text() == "10.37 pp\n"


def test_compaction_event_records_failure_cause_and_wall_without_timing(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("AGORA_TIMING", raising=False)
    monkeypatch.setattr(cli.policy, "MAX_TURNS", 6)
    monkeypatch.setattr(cli.policy, "FINAL_TURNS", 0)
    monkeypatch.setattr(cli.policy, "CONTEXT_TOKENS", 3000)
    monkeypatch.setattr(cli.policy, "KEEP_RECENT_TOKENS", 400)
    monkeypatch.setattr(cli.policy, "CHARS_PER_TOKEN", 1.0)
    monkeypatch.setattr(
        cli.tools,
        "SPECS",
        [
            {
                "type": "function",
                "function": {"name": "grep", "description": "", "parameters": {}},
            }
        ],
    )
    monkeypatch.setattr(cli.tools, "dispatch", lambda name, args, ctx: "x" * 900)

    class APITimeoutError(Exception):
        pass

    def summarize(request):
        raise APITimeoutError("Request timed out.")

    replies = [
        {**call("grep", {"pattern": "m"}, f"c{i}"), "usage": {"total_tokens": 1}}
        for i in range(4)
    ]
    replies.append(
        {**call("answer", {"value": "10.37 pp"}, "c9"), "usage": {"total_tokens": 1}}
    )
    trajectory = cli.run_task(
        TASK,
        tmp_path,
        client=scripted(*replies),
        ctx=CTX,
        summarize=summarize,
    )

    assert trajectory["compactions"]
    for event in trajectory["compactions"]:
        assert event["fallback"] is True
        assert event["failure_cause"] == "timeout"
        assert event["error"].startswith("APITimeoutError")
        assert isinstance(event["summary_wall_s"], float)
        assert event["summary_wall_s"] >= 0.0
    assert trajectory["status"] == "ok"
    assert trajectory["answered"] is True
    assert (tmp_path / "answer.txt").read_text() == "10.37 pp\n"


def test_python_scratch_is_per_episode(tmp_path, monkeypatch):
    monkeypatch.delenv("AGORA_SCRATCH", raising=False)
    data = tmp_path / "data"
    (data / "documents" / TASK.domain).mkdir(parents=True)
    ctx = cli.tools.Context(domain=TASK.domain, data_dir=data, index_dir=AGORA)

    first = scripted(
        call("python", {"code": "open('notes.md', 'w').write('first episode')"}, "c1"),
        call("answer", {"value": "10.37 pp"}, "c2"),
    )
    cli.run_task(TASK, tmp_path / "one", client=first, ctx=ctx)
    assert (tmp_path / "one" / "scratch" / "notes.md").read_text() == "first episode"
    assert "AGORA_SCRATCH" not in os.environ

    second = scripted(
        call("python", {"code": "open('notes.md').read()"}, "c3"),
        call("answer", {"value": "10.37 pp"}, "c4"),
    )
    trajectory = cli.run_task(TASK, tmp_path / "two", client=second, ctx=ctx)

    assert "FileNotFoundError" in trajectory["tool_calls"][0]["output"]
    assert not (tmp_path / "two" / "scratch" / "notes.md").exists()
    assert "AGORA_SCRATCH" not in os.environ


def test_main_resolves_the_task_id(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "tasks").mkdir(parents=True)
    (data / "tasks" / "Finance.jsonl").write_text(
        json.dumps(
            {
                "id": TASK.qid,
                "domain": TASK.domain,
                "query": TASK.query,
                "answer": TASK.gold,
            }
        )
        + "\n"
    )
    monkeypatch.setattr(cli.tasks, "TASKS_DIR", data / "tasks")
    monkeypatch.setenv("AGORA_DOMAIN", TASK.domain)
    monkeypatch.setattr(
        cli, "_client", lambda: scripted({**call("answer", {"value": "10.37 pp"})})
    )

    assert cli.main(["--task", TASK.qid, "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "answer.txt").read_text() == "10.37 pp\n"

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--task", "Nope/q_9", "--out", str(tmp_path / "x")])
    assert exit_info.value.code == 2


def test_interrupt_still_writes_a_partial_trajectory(tmp_path):
    def interrupted(messages, specs, force=None):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cli.run_task(TASK, tmp_path, client=interrupted, ctx=CTX)
    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    assert trajectory["status"] == "error"
    assert trajectory["answered"] is False
    assert trajectory["infra_error"] is None
    assert trajectory["error"].startswith("KeyboardInterrupt")
    assert not (tmp_path / "answer.txt").exists()


def test_text_reply_is_not_an_answer(tmp_path):
    client = scripted({"role": "assistant", "content": "the answer is 10.37 pp"})

    trajectory = cli.run_task(TASK, tmp_path, client=client, ctx=CTX)

    assert trajectory["status"] == "ok"
    assert trajectory["answered"] is False
    assert trajectory["stop_reason"] == "text_reply"
    assert trajectory["answer"] is None
    assert not (tmp_path / "answer.txt").exists()


def test_empty_final_turn_is_not_an_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.policy, "EMPTY_TURN_RETRIES", 0)
    client = scripted({"role": "assistant", "content": None})

    trajectory = cli.run_task(TASK, tmp_path, client=client, ctx=CTX)

    assert trajectory["answered"] is False
    assert trajectory["stop_reason"] == "empty_turn"
    assert not (tmp_path / "answer.txt").exists()


def test_empty_length_reply_updates_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.policy, "EMPTY_TURN_RETRIES", 0)
    client = scripted(
        {
            "role": "assistant",
            "content": None,
            "_finish_reason": "length",
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 8192,
                "total_tokens": 8392,
                "completion_tokens_details": {"reasoning_tokens": 8000},
            },
        }
    )

    trajectory = cli.run_task(TASK, tmp_path, client=client, ctx=CTX)

    assert trajectory["stop_reason"] == "empty_turn"
    diagnostics = trajectory["diagnostics"]
    assert diagnostics["calls"] == 1
    assert diagnostics["length_replies"] == 1
    assert diagnostics["empty_replies"] == 1
    assert diagnostics["finish_reasons"] == {"length": 1}
    assert diagnostics["last_finish_reason"] == "length"
    assert diagnostics["reasoning_tokens"] == 8000
    assert diagnostics["reasoning_reported_calls"] == 1


def test_unanswered_episode_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.policy, "MAX_TURNS", 1)
    monkeypatch.setattr(cli.policy, "FINAL_TURNS", 0)
    first = scripted(call("teleport", {}))

    trajectory = cli.run_task(TASK, tmp_path, client=first, ctx=CTX)

    assert trajectory["status"] == "ok"
    assert trajectory["answered"] is False
    assert trajectory["stop_reason"] == "max_turns"
    assert trajectory["answer"] is None
    assert not (tmp_path / "answer.txt").exists()

    second = scripted(call("answer", {"value": "10.37 pp"}))
    again = cli.run_task(TASK, tmp_path, client=second, ctx=CTX)

    assert again["answered"] is True
    assert (tmp_path / "answer.txt").read_text() == "10.37 pp\n"


def test_trajectory_records_the_retry_count(tmp_path):
    client = scripted(call("answer", {"value": "10.37 pp"}))
    client.stats = {"attempts": 2, "retries": 1, "errors": ["ServerError"]}

    trajectory = cli.run_task(TASK, tmp_path, client=client, ctx=CTX)

    assert trajectory["answered"] is True
    assert trajectory["retries"] == 1


def test_episode_completes_after_a_transient_500(tmp_path, monkeypatch):
    from types import SimpleNamespace

    class ServerError(Exception):
        status_code = 500

    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise ServerError("upstream failed")
            tool_call = SimpleNamespace(
                model_dump=lambda: {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "answer",
                        "arguments": json.dumps({"value": "10.37 pp"}),
                    },
                }
            )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=None, tool_calls=[tool_call]),
                        finish_reason="tool_calls",
                    )
                ],
                usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 1}),
            )

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(cli, "_SLEEP", lambda _: None)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    trajectory = cli.run_task(TASK, tmp_path, client=cli._client(), ctx=CTX)

    assert trajectory["answered"] is True
    assert trajectory["retries"] == 1
    assert trajectory["infra_error"] is None
    assert trajectory["diagnostics"]["finish_reasons"] == {"tool_calls": 1}
    assert trajectory["diagnostics"]["last_finish_reason"] == "tool_calls"
    assert (tmp_path / "answer.txt").read_text() == "10.37 pp\n"


def _reply(content="10.37 pp", finish_reason="stop", reasoning_tokens=None):
    from types import SimpleNamespace

    def usage_dump():
        usage = {"total_tokens": 1}
        if reasoning_tokens is not None:
            usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
        return usage

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=None),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(model_dump=usage_dump),
    )


def _fake_endpoint(monkeypatch, completions):
    """Replace the SDK endpoint; ``_client`` imports it at call time."""
    from types import SimpleNamespace

    import openai

    class Endpoint:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=completions)

    monkeypatch.setattr(openai, "OpenAI", Endpoint)
    return openai


def _stream_chunk(content=None, tool_calls=None, reasoning=None, finish_reason=None):
    from types import SimpleNamespace

    delta = SimpleNamespace(
        content=content,
        reasoning=reasoning,
        tool_calls=tool_calls,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
        usage=None,
    )


def _tool_delta(index, call_id=None, name=None, arguments=None, call_type=None):
    from types import SimpleNamespace

    return SimpleNamespace(
        index=index,
        id=call_id,
        type=call_type,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_client_maps_force_to_tool_choice(monkeypatch):
    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            return _reply()

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("RRSI_API_KEY", "dummy")
    client = cli._client()

    client([{"role": "user", "content": "q"}], cli.tools.SPECS, force="required")
    client([{"role": "user", "content": "q"}], cli.tools.SPECS, force="answer")
    client([{"role": "user", "content": "q"}], cli.tools.SPECS)

    assert requests[0]["tool_choice"] == "required"
    assert requests[1]["tool_choice"] == {
        "type": "function",
        "function": {"name": "answer"},
    }
    assert "tool_choice" not in requests[2]
    assert requests[0]["tools"] == requests[1]["tools"] == cli.tools.SPECS


def test_client_reports_a_rejected_tool_choice_and_retries_once(monkeypatch, capsys):
    class Rejected(Exception):
        pass

    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            if "tool_choice" in kwargs:
                raise Rejected("tool_choice is not supported")
            return _reply()

    openai = _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(openai, "BadRequestError", Rejected)
    monkeypatch.setattr(openai, "UnprocessableEntityError", Rejected)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("RRSI_API_KEY", "dummy")

    reply = cli._client()(
        [{"role": "user", "content": "q"}], cli.tools.SPECS, force="answer"
    )

    assert reply["content"] == "10.37 pp"
    assert len(requests) == 2
    assert "tool_choice" in requests[0]
    assert "tool_choice" not in requests[1]
    assert "rejected tool_choice" in capsys.readouterr().err


def test_client_retries_a_transient_500_then_succeeds(monkeypatch):
    class ServerError(Exception):
        status_code = 500

    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            if len(requests) == 1:
                raise ServerError("upstream failed")
            return _reply()

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(cli, "_SLEEP", lambda _: None)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    client = cli._client()
    reply = client([{"role": "user", "content": "q"}], cli.tools.SPECS)

    assert reply["content"] == "10.37 pp"
    assert len(requests) == 2
    assert requests[0]["timeout"] == cli.REQUEST_TIMEOUT_S
    assert client.stats["retries"] == 1


def test_client_retries_a_timeout_to_the_bound(monkeypatch):
    import openai

    class Timeout(Exception):
        pass

    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            raise Timeout("no reply")

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(openai, "APITimeoutError", Timeout)
    monkeypatch.setattr(cli, "_SLEEP", lambda _: None)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    client = cli._client()
    with pytest.raises(Timeout):
        client([{"role": "user", "content": "q"}], cli.tools.SPECS)

    assert len(calls) == cli.REQUEST_RETRIES + 1
    assert client.stats["retries"] == cli.REQUEST_RETRIES


def test_client_does_not_retry_a_400(monkeypatch):
    class BadRequest(Exception):
        status_code = 400

    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            raise BadRequest("bad request")

    openai = _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(openai, "BadRequestError", BadRequest)
    monkeypatch.setattr(openai, "UnprocessableEntityError", BadRequest)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    client = cli._client()
    with pytest.raises(BadRequest):
        client([{"role": "user", "content": "q"}], cli.tools.SPECS)

    assert len(calls) == 1
    assert client.stats["retries"] == 0


def test_client_drops_a_rejected_seed(monkeypatch):
    class Rejected(Exception):
        pass

    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(dict(kwargs))
            if "seed" in kwargs:
                raise Rejected("seed is not supported")
            return _reply()

    openai = _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(openai, "BadRequestError", Rejected)
    monkeypatch.setattr(openai, "UnprocessableEntityError", Rejected)
    monkeypatch.setattr(cli, "SEED", 7)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    client = cli._client()
    client([{"role": "user", "content": "q"}], cli.tools.SPECS)
    client([{"role": "user", "content": "q"}], cli.tools.SPECS)

    assert ["seed" in request for request in requests] == [True, False, False]


def test_client_non_streaming_returns_finish_reason_and_reasoning_tokens(monkeypatch):
    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            return _reply(content=None, finish_reason="length", reasoning_tokens=600)

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.delenv("AGORA_TIMING", raising=False)

    reply = cli._client()([{"role": "user", "content": "q"}], cli.tools.SPECS)

    assert "stream" not in requests[0]
    assert "stream_options" not in requests[0]
    assert reply["content"] is None
    assert reply["_finish_reason"] == "length"
    assert reply["usage"]["completion_tokens_details"] == {"reasoning_tokens": 600}
    assert "_timing" not in reply


def test_summarizer_has_no_tools_and_keeps_thinking_on(monkeypatch):
    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            return _reply("checkpoint", reasoning_tokens=2)

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setattr(cli.policy, "SUMMARY_REASONING_EFFORT", None)

    result = cli._summarizer()("compress this")

    assert result == {
        "content": "checkpoint",
        "usage": {
            "total_tokens": 1,
            "completion_tokens_details": {"reasoning_tokens": 2},
        },
        "truncated": False,
        "finish_reason": "stop",
    }
    assert "tools" not in requests[0]
    assert requests[0]["temperature"] == 0.0
    assert requests[0]["max_tokens"] == cli.policy.SUMMARY_MAX_TOKENS
    assert requests[0]["timeout"] == cli.SUMMARY_TIMEOUT_S
    assert "extra_body" not in requests[0]


def test_summary_timeout_default_and_override():
    def read(override=None):
        env = {
            key: value
            for key, value in os.environ.items()
            if key != "AGORA_SUMMARY_TIMEOUT_S"
        }
        if override is not None:
            env["AGORA_SUMMARY_TIMEOUT_S"] = override
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, cli; print(json.dumps(cli.SUMMARY_TIMEOUT_S))",
            ],
            cwd=AGORA,
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    assert read() == 900.0
    assert read("12.5") == 12.5
    assert read("0.2") == 1.0


def test_summarizer_flags_a_truncated_checkpoint(monkeypatch):
    class Completions:
        def create(self, **kwargs):
            return _reply("partial", finish_reason="length")

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    result = cli._summarizer()("compress")
    assert result["truncated"] is True
    assert result["finish_reason"] == "length"


def test_summarizer_passes_the_effort_override(monkeypatch):
    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            return _reply("checkpoint")

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setattr(cli.policy, "SUMMARY_REASONING_EFFORT", "none")

    cli._summarizer()("compress")

    assert requests[0]["extra_body"] == {
        "chat_template_kwargs": {"reasoning_effort": "none"}
    }
    assert requests[0]["timeout"] == cli.SUMMARY_TIMEOUT_S


def test_summarizer_retries_a_timeout_once_then_succeeds(monkeypatch):
    import openai

    class Timeout(Exception):
        pass

    calls = []
    sleeps = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise Timeout("timed out")
            return _reply("checkpoint")

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(openai, "APITimeoutError", Timeout)
    monkeypatch.setattr(cli, "_SLEEP", lambda seconds: sleeps.append(seconds))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    result = cli._summarizer()("compress this")

    assert result["content"] == "checkpoint"
    assert len(calls) == 2
    assert calls[0]["timeout"] == cli.SUMMARY_TIMEOUT_S
    assert calls[1]["timeout"] == cli.SUMMARY_TIMEOUT_S
    assert len(sleeps) == 1


def test_summarizer_retries_a_transient_error_only_once(monkeypatch):
    import openai

    class Timeout(Exception):
        pass

    calls = []
    sleeps = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            raise Timeout("no reply")

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(openai, "APITimeoutError", Timeout)
    monkeypatch.setattr(cli, "_SLEEP", lambda seconds: sleeps.append(seconds))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    with pytest.raises(Timeout):
        cli._summarizer()("compress")

    assert cli.SUMMARY_RETRIES == 1
    assert len(calls) == cli.SUMMARY_RETRIES + 1 == 2
    assert len(sleeps) == 1


def test_summarizer_retries_a_500_once(monkeypatch):
    class ServerError(Exception):
        status_code = 500

    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise ServerError("upstream failed")
            return _reply("checkpoint")

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(cli, "_SLEEP", lambda _: None)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    result = cli._summarizer()("compress")

    assert result["content"] == "checkpoint"
    assert len(calls) == 2
    assert calls[0]["timeout"] == cli.SUMMARY_TIMEOUT_S


def test_summarizer_does_not_retry_a_400(monkeypatch):
    class BadRequest(Exception):
        status_code = 400

    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            raise BadRequest("bad request")

    openai = _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(openai, "BadRequestError", BadRequest)
    monkeypatch.setattr(openai, "UnprocessableEntityError", BadRequest)
    monkeypatch.setattr(cli.policy, "SUMMARY_REASONING_EFFORT", None)
    monkeypatch.setattr(cli, "_SLEEP", lambda _: pytest.fail("should not sleep"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    with pytest.raises(BadRequest):
        cli._summarizer()("compress")

    assert len(calls) == 1


def test_timing_streams_and_splits_ttft_from_decode(monkeypatch):
    from types import SimpleNamespace

    requests = []
    usage = {
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
        "completion_tokens_details": {"reasoning_tokens": 3},
    }

    class Stream:
        def __init__(self, chunks):
            self._chunks = iter(chunks)
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._chunks)

        def close(self):
            self.closed = True

    stream = Stream(
        [
            _stream_chunk(content="10.37 "),
            _stream_chunk(content="pp"),
            _stream_chunk(
                tool_calls=[_tool_delta(0, "c1", "answer", '{"val', "function")]
            ),
            _stream_chunk(tool_calls=[_tool_delta(1, "c2", "grep", '{"pat')]),
            _stream_chunk(
                tool_calls=[
                    _tool_delta(0, None, None, 'ue": "10.37 pp"}'),
                    _tool_delta(1, None, None, 'tern": "m"}'),
                ],
                finish_reason="tool_calls",
            ),
            SimpleNamespace(
                choices=[],
                usage=SimpleNamespace(model_dump=lambda: dict(usage)),
            ),
        ]
    )

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            return stream

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("AGORA_TIMING", "1")
    ticks = iter([0.0, 2.0, 5.0])
    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=lambda: next(ticks)))

    reply = cli._client()(
        [{"role": "user", "content": "q"}], cli.tools.SPECS, force="answer"
    )

    assert requests[0]["stream"] is True
    assert requests[0]["stream_options"] == {"include_usage": True}
    assert reply["content"] == "10.37 pp"
    assert reply["_finish_reason"] == "tool_calls"
    assert reply["tool_calls"] == [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "answer", "arguments": '{"value": "10.37 pp"}'},
        },
        {
            "id": "c2",
            "type": "function",
            "function": {"name": "grep", "arguments": '{"pattern": "m"}'},
        },
    ]
    assert reply["usage"] == usage
    timing = reply["_timing"]
    assert timing["wall_s"] == 5.0
    assert timing["ttft_s"] == 2.0
    assert 0 <= timing["ttft_s"] <= timing["wall_s"]
    assert timing["decode_s"] == timing["wall_s"] - timing["ttft_s"]
    assert timing["prompt_tokens"] == 12
    assert timing["completion_tokens"] == 5
    assert stream.closed is True


def test_timing_streams_an_empty_length_reply(monkeypatch):
    from types import SimpleNamespace

    marker = "SECRET-REASONING-TEXT"
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 8192,
        "total_tokens": 8292,
        "completion_tokens_details": {"reasoning_tokens": 8000},
    }
    chunks = [
        _stream_chunk(reasoning=marker),
        _stream_chunk(finish_reason="length"),
        SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(model_dump=lambda: dict(usage)),
        ),
    ]
    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            return chunks

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("AGORA_TIMING", "1")

    reply = cli._client()([{"role": "user", "content": "q"}], cli.tools.SPECS)

    assert requests[0]["stream"] is True
    assert reply["content"] is None
    assert reply["_finish_reason"] == "length"
    assert reply["usage"] == usage
    timing = reply["_timing"]
    assert timing["prompt_tokens"] == 100
    assert timing["completion_tokens"] == 8192
    assert marker not in json.dumps(reply)


def test_read_stream_captures_finish_reason_when_delta_is_absent():
    from types import SimpleNamespace

    chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=None, finish_reason="stop")],
        usage=None,
    )

    message, timing = cli._read_stream([chunk], cli.time.monotonic())

    assert message["_finish_reason"] == "stop"
    assert message["content"] is None
    assert timing["wall_s"] >= 0.0


def test_timing_retry_wall_includes_failed_attempt_and_backoff(monkeypatch):
    from types import SimpleNamespace

    class ServerError(Exception):
        status_code = 500

    class Stream:
        def __init__(self, chunks):
            self._chunks = iter(chunks)

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._chunks)

        def close(self):
            pass

    requests = []
    usage = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            if len(requests) == 1:
                raise ServerError("upstream failed")
            return Stream(
                [
                    _stream_chunk(content="10.37 pp"),
                    SimpleNamespace(
                        choices=[],
                        usage=SimpleNamespace(model_dump=lambda: dict(usage)),
                    ),
                ]
            )

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(cli, "_SLEEP", lambda _: None)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("AGORA_TIMING", "1")
    ticks = iter([0.0, 4.0, 6.0])
    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=lambda: next(ticks)))

    client = cli._client()
    reply = client([{"role": "user", "content": "q"}], cli.tools.SPECS)

    assert len(requests) == 2
    assert client.stats["retries"] == 1
    timing = reply["_timing"]
    assert timing["wall_s"] == 6.0
    assert timing["ttft_s"] == 4.0
    assert timing["decode_s"] == 2.0


def test_timing_drops_rejected_stream_options(monkeypatch, capsys):
    class Rejected(Exception):
        pass

    class Stream:
        def __init__(self, chunks):
            self._chunks = iter(chunks)

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._chunks)

        def close(self):
            pass

    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            if "stream_options" in kwargs:
                raise Rejected("stream_options is not supported")
            return Stream([_stream_chunk(content="10.37 pp")])

    openai = _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(openai, "BadRequestError", Rejected)
    monkeypatch.setattr(openai, "UnprocessableEntityError", Rejected)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("AGORA_TIMING", "1")

    client = cli._client()
    reply = client([{"role": "user", "content": "q"}], cli.tools.SPECS, force="answer")

    assert len(requests) == 2
    assert requests[0]["stream"] is True
    assert "stream_options" in requests[0]
    assert requests[0]["tool_choice"]["function"]["name"] == "answer"
    assert "stream_options" not in requests[1]
    assert requests[1]["stream"] is True
    assert requests[1]["tool_choice"]["function"]["name"] == "answer"
    assert reply["content"] == "10.37 pp"
    assert "rejected stream_options" in capsys.readouterr().err

    second = client([{"role": "user", "content": "q"}], cli.tools.SPECS, force="answer")
    assert second["content"] == "10.37 pp"
    assert len(requests) == 3
    assert "stream_options" not in requests[2]
    assert requests[2]["tool_choice"]["function"]["name"] == "answer"


def test_timing_non_streaming_fallback_keeps_finish_reason(monkeypatch, capsys):
    class Rejected(Exception):
        pass

    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(dict(kwargs))
            if "stream" in kwargs:
                raise Rejected("stream is not supported")
            return _reply(finish_reason="length", reasoning_tokens=4)

    openai = _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setattr(openai, "BadRequestError", Rejected)
    monkeypatch.setattr(openai, "UnprocessableEntityError", Rejected)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("AGORA_TIMING", "1")

    reply = cli._client()([{"role": "user", "content": "q"}], cli.tools.SPECS)

    assert len(requests) == 2
    assert requests[0]["stream"] is True
    assert "stream" not in requests[1]
    assert reply["_finish_reason"] == "length"
    assert reply["usage"]["completion_tokens_details"] == {"reasoning_tokens": 4}
    assert "rejected stream" in capsys.readouterr().err


def test_timing_block_is_written_to_trajectory_and_not_messages(tmp_path, monkeypatch):
    monkeypatch.setenv("AGORA_TIMING", "1")
    monkeypatch.setattr(cli.tools, "dispatch", lambda name, args, ctx: "ok")
    replies = [
        {
            **call("grep", {"pattern": "margin"}),
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "total_tokens": 110,
                "completion_tokens_details": {"reasoning_tokens": 4},
            },
            "_finish_reason": "tool_calls",
            "_timing": {
                "wall_s": 1.0,
                "ttft_s": 0.25,
                "decode_s": 0.75,
                "prompt_tokens": 100,
                "completion_tokens": 10,
            },
        },
        {
            **call("answer", {"value": "10.37 pp"}, "c2"),
            "usage": {
                "prompt_tokens": 40,
                "completion_tokens": 6,
                "total_tokens": 46,
            },
            "_finish_reason": "tool_calls",
            "_timing": {
                "wall_s": 0.5,
                "ttft_s": 0.1,
                "decode_s": 0.4,
                "prompt_tokens": 40,
                "completion_tokens": 6,
            },
        },
    ]
    trajectory = cli.run_task(TASK, tmp_path, client=scripted(*replies), ctx=CTX)

    timing = trajectory["timing"]
    assert timing["enabled"] is True
    assert timing["wall_time_s"] == trajectory["wall_time_s"]
    assert timing["model"]["calls"] == 2
    assert timing["model"]["prompt_tokens"] == 140
    assert timing["model"]["completion_tokens"] == 16
    assert timing["model"]["reasoning_tokens"] == 4
    assert timing["model"]["reasoning_reported_calls"] == 1
    assert timing["model"]["wall_s"] == pytest.approx(1.5)
    assert timing["model"]["ttft_s"] == pytest.approx(0.35)
    assert timing["model"]["decode_s"] == pytest.approx(1.15)
    assert [entry["turn"] for entry in timing["model"]["calls_detail"]] == [1, 2]
    assert timing["model"]["calls_detail"][0]["prompt_tokens"] == 100
    assert timing["model"]["calls_detail"][1]["completion_tokens"] == 6
    assert [c["finish_reason"] for c in timing["model"]["calls_detail"]] == [
        "tool_calls",
        "tool_calls",
    ]
    assert timing["model"]["calls_detail"][0]["reasoning_tokens"] == 4
    assert timing["model"]["calls_detail"][1]["reasoning_tokens"] is None
    assert timing["tools"]["all"]["calls"] == timing["tools"]["grep"]["calls"] == 1
    assert timing["tools"]["all"]["errors"] == timing["tools"]["grep"]["errors"] == 0
    assert timing["tools"]["all"]["wall_s"] >= 0.0
    assert timing["summary"] == {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "wall_s": 0.0,
        "reasoning_tokens": 0,
        "reasoning_reported_calls": 0,
        "finish_reasons": {},
        "last_finish_reason": None,
    }
    assert trajectory["diagnostics"] == {
        "calls": 2,
        "finish_reasons": {"tool_calls": 2},
        "last_finish_reason": "tool_calls",
        "length_replies": 0,
        "empty_replies": 0,
        "reasoning_tokens": 4,
        "reasoning_reported_calls": 1,
    }
    assert timing["retrieval"]["embed_model_load_s"] == 0.0
    assert timing["retrieval"]["rerank_s"] == 0.0
    assert timing["unaccounted_s"] == (
        timing["wall_time_s"]
        - (
            timing["model"]["wall_s"]
            + timing["summary"]["wall_s"]
            + timing["tools"]["all"]["wall_s"]
        )
    )
    for message in trajectory["messages"]:
        assert "_timing" not in message
        assert "_finish_reason" not in message
        assert "usage" not in message


def test_timing_off_keeps_non_streaming_request_and_no_timing_block(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("AGORA_TIMING", raising=False)
    monkeypatch.setattr(cli.policy, "EMPTY_TURN_RETRIES", 0)
    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            return _reply()

    _fake_endpoint(monkeypatch, Completions())
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    reply = cli._client()([{"role": "user", "content": "q"}], cli.tools.SPECS)

    assert "stream" not in requests[0]
    assert "stream_options" not in requests[0]
    assert "_timing" not in reply

    trajectory = cli.run_task(
        TASK,
        tmp_path,
        client=scripted(
            {
                "role": "assistant",
                "content": None,
                "_finish_reason": "length",
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 8192,
                    "total_tokens": 8292,
                    "completion_tokens_details": {"reasoning_tokens": 8000},
                },
            }
        ),
        ctx=CTX,
    )
    assert "timing" not in trajectory
    assert trajectory["stop_reason"] == "empty_turn"
    diagnostics = trajectory["diagnostics"]
    assert diagnostics["length_replies"] == 1
    assert diagnostics["empty_replies"] == 1
    assert diagnostics["finish_reasons"] == {"length": 1}
    assert diagnostics["last_finish_reason"] == "length"
    assert diagnostics["reasoning_tokens"] == 8000
    assert diagnostics["reasoning_reported_calls"] == 1
    for message in trajectory["messages"]:
        assert "_timing" not in message
        assert "_finish_reason" not in message
        assert "usage" not in message


def test_diagnostics_finish_reason_counts_are_bounded():
    counts = {}
    for index in range(12):
        cli._record_finish_reason(counts, f"{index:02d}-" + "x" * 80)
    cli._record_finish_reason(counts, None)

    assert len(counts) <= cli.FINISH_REASON_LIMIT + 1
    assert all(len(key) <= cli.FINISH_REASON_MAX_CHARS for key in counts)
    assert sum(counts.values()) == 12
    assert counts["other"] == 4


def test_reasoning_tokens_accepts_top_level_field_and_rejects_non_finite():
    assert cli._reasoning_tokens({"reasoning_tokens": 7}) == (7, True)
    assert cli._reasoning_tokens(
        {"completion_tokens_details": {"reasoning_tokens": float("nan")}}
    ) == (0, False)
    assert cli._reasoning_tokens(
        {"completion_tokens_details": {"reasoning_tokens": float("inf")}}
    ) == (0, False)


def test_timing_records_tool_and_retrieval_stats(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AGORA_TIMING", "1")
    frozen = {
        "embed_model_load_s": 0.5,
        "embed_s": 1.0,
        "bm25_s": 0.1,
        "dense_s": 0.2,
        "rerank_s": 0.3,
        "rerank_attempts": 2,
    }
    monkeypatch.setattr(cli.tools.index_search, "timing_stats", lambda: dict(frozen))
    fallbacks = {"count": 0}
    monkeypatch.setattr(
        cli.tools.index_search,
        "retrieval_stats",
        lambda: {
            "rerank_fallbacks": fallbacks["count"],
            "rerank_calls": 1,
            "last_rerank_error": "reranker down" if fallbacks["count"] else None,
        },
    )

    def dispatch(name, args, ctx):
        if name == "grep":
            fallbacks["count"] = 1
            return "hit"
        raise RuntimeError("tool failed")

    monkeypatch.setattr(cli.tools, "dispatch", dispatch)
    replies = [
        call("grep", {"pattern": "margin"}),
        call("python", {"code": "x"}, "c2"),
        call("answer", {"value": "10.37 pp"}, "c3"),
    ]
    trajectory = cli.run_task(TASK, tmp_path, client=scripted(*replies), ctx=CTX)

    timing = trajectory["timing"]
    assert timing["tools"]["all"]["calls"] == 2
    assert timing["tools"]["all"]["errors"] == 1
    assert timing["tools"]["grep"]["calls"] == 1
    assert timing["tools"]["grep"]["errors"] == 0
    assert timing["tools"]["grep"]["wall_s"] >= 0.0
    assert timing["tools"]["python"]["calls"] == 1
    assert timing["tools"]["python"]["errors"] == 1
    assert timing["retrieval"] == frozen
    assert "warning: rerank fallback: reranker down" in capsys.readouterr().err
    assert trajectory["status"] == "ok"


def test_timing_summary_call_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("AGORA_TIMING", "1")
    monkeypatch.setattr(cli.policy, "MAX_TURNS", 6)
    monkeypatch.setattr(cli.policy, "FINAL_TURNS", 0)
    monkeypatch.setattr(cli.policy, "CONTEXT_TOKENS", 3000)
    monkeypatch.setattr(cli.policy, "KEEP_RECENT_TOKENS", 400)
    monkeypatch.setattr(cli.policy, "CHARS_PER_TOKEN", 1.0)
    monkeypatch.setattr(
        cli.tools,
        "SPECS",
        [
            {
                "type": "function",
                "function": {"name": "grep", "description": "", "parameters": {}},
            }
        ],
    )
    monkeypatch.setattr(cli.tools, "dispatch", lambda name, args, ctx: "x" * 900)

    def summarize(request):
        return {
            "content": "## Objective\n- q\n\n## Evidence\n- x",
            "usage": {
                "prompt_tokens": 40,
                "completion_tokens": 4,
                "total_tokens": 44,
                "completion_tokens_details": {"reasoning_tokens": 3},
            },
            "finish_reason": "stop",
        }

    replies = [
        {
            **call("grep", {"pattern": "m"}, f"c{i}"),
            "usage": {"total_tokens": 13},
            "_timing": {
                "wall_s": 0.5,
                "ttft_s": 0.2,
                "decode_s": 0.3,
                "prompt_tokens": 11,
                "completion_tokens": 2,
            },
        }
        for i in range(4)
    ]
    replies.append(
        {
            **call("answer", {"value": "10.37 pp"}, "c9"),
            "usage": {"total_tokens": 13},
            "_timing": {
                "wall_s": 0.5,
                "ttft_s": 0.2,
                "decode_s": 0.3,
                "prompt_tokens": 11,
                "completion_tokens": 2,
            },
        }
    )
    trajectory = cli.run_task(
        TASK,
        tmp_path,
        client=scripted(*replies),
        ctx=CTX,
        summarize=summarize,
        notes=lambda: "notes evidence",
    )

    timing = trajectory["timing"]
    compactions = len(trajectory["compactions"])
    assert compactions >= 1
    assert timing["summary"]["calls"] == compactions
    assert timing["summary"]["prompt_tokens"] == 40 * compactions
    assert timing["summary"]["completion_tokens"] == 4 * compactions
    assert timing["summary"]["wall_s"] >= 0.0
    assert timing["summary"]["finish_reasons"] == {"stop": compactions}
    assert timing["summary"]["last_finish_reason"] == "stop"
    assert timing["summary"]["reasoning_tokens"] == 3 * compactions
    assert timing["summary"]["reasoning_reported_calls"] == compactions
    assert timing["model"]["calls"] == trajectory["turns"] == 5
    assert timing["model"]["prompt_tokens"] == 55
    assert timing["model"]["completion_tokens"] == 10

    error_client = scripted(
        {**call("grep", {"pattern": "margin"}), "usage": {"total_tokens": 3}}
    )
    calls = []

    def failing(messages, specs, force=None):
        calls.append(messages)
        if len(calls) > 1:
            raise ConnectionError("endpoint down")
        return error_client(messages, specs)

    bad = tmp_path / "error"
    failed = cli.run_task(TASK, bad, client=failing, ctx=CTX)
    assert failed["status"] == "error"
    assert failed["timing"]["enabled"] is True
    assert failed["timing"]["model"]["calls"] == 2
    assert failed["timing"]["model"]["calls_detail"][-1]["prompt_tokens"] == 0
    assert failed["timing"]["model"]["calls_detail"][-1]["decode_s"] >= 0.0
    assert failed["timing"]["model"]["calls_detail"][-1]["finish_reason"] is None
    assert failed["timing"]["model"]["calls_detail"][-1]["reasoning_tokens"] is None
    on_disk = json.loads((bad / "trajectory.json").read_text())
    assert on_disk["timing"]["enabled"] is True


def test_live_logs_finish_reason_and_reasoning_tokens(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "LIVE", True)
    monkeypatch.setattr(cli.policy, "EMPTY_TURN_RETRIES", 0)
    reply = {
        "role": "assistant",
        "content": None,
        "_finish_reason": "length",
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 8192,
            "total_tokens": 8292,
            "completion_tokens_details": {"reasoning_tokens": 8000},
        },
    }

    trajectory = cli.run_task(TASK, tmp_path, client=scripted(reply), ctx=CTX)

    live_log = (tmp_path / "live.log").read_text()
    assert "finish_reason=length" in live_log
    assert "reasoning_tokens=8000" in live_log

    events = [
        json.loads(line) for line in (tmp_path / "live.jsonl").read_text().splitlines()
    ]
    replies = [event for event in events if event["event"] == "model_reply"]
    assert len(replies) == 1
    assert replies[0]["finish_reason"] == "length"
    assert replies[0]["reasoning_tokens"] == 8000
    for message in trajectory["messages"]:
        assert "_finish_reason" not in message
        assert "usage" not in message
        assert "reasoning" not in json.dumps(message)
