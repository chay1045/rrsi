"""Issue #09: the Agora Domain adapter, with no model, Docker or network.

The unit tests cover the frozen split, the score fold, the guard scan, the
gold-redacted task stage, the leakage denylist and every component family.
``run()`` itself is exercised by ``rrsi.py --domain agora smoke``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rrsi.components import K, normalize  # noqa: E402
from rrsi.critic import precheck  # noqa: E402
from rrsi.domain import load_domain  # noqa: E402

DOMAIN = load_domain("agora")
ADAPTER = sys.modules["domains.agora.adapter"]

ROWS = [
    {
        "id": "q_0001",
        "domain": "Finance & Economics",
        "query": "what is the margin?",
        "answer": "10.37 pp",
        "reference_files": [{"path": "documents/Finance & Economics/a.md"}],
    },
    {
        "id": "q_0002",
        "domain": "Finance & Economics",
        "query": "what is the rate?",
        "answer": "6.3",
        "reference_files": [],
    },
]


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / "Finance & Economics.jsonl").write_text(
        "\n".join(json.dumps(row) for row in ROWS) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(ADAPTER.agora_tasks, "TASKS_DIR", tasks_dir)
    ADAPTER._load_tasks.cache_clear()
    DOMAIN._critic_patterns = None
    yield tasks_dir
    ADAPTER._load_tasks.cache_clear()
    DOMAIN._critic_patterns = None


def test_frozen_split_is_stratified_and_disjoint():
    evolve, heldout, smoke = (
        set(DOMAIN.evolve_ids()),
        set(DOMAIN.heldout_ids()),
        set(DOMAIN.smoke_ids()),
    )
    assert (len(evolve), len(heldout), len(smoke)) == (24, 24, 8)
    assert not (evolve & heldout or evolve & smoke or heldout & smoke)
    domains = {task_id.rpartition("/")[0] for task_id in evolve | heldout | smoke}
    assert len(domains) == 8


def test_score_folds_exact_match_tokens_and_missing(tmp_path, corpus):
    runs = tmp_path / "runs"
    job = runs / "jobs" / "base"
    for trial, answer, tokens, answered in (
        (0, "10.37 pp\n", 123, True),
        (1, None, None, False),
    ):
        out = job / f"s{trial}" / "Finance & Economics__q_0001"
        out.mkdir(parents=True)
        (out / "trajectory.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "answered": answered,
                    "usage": {"total_tokens": tokens or 0},
                }
            )
        )
        if answer is not None:
            (out / "answer.txt").write_text(answer)
    out = job / "s0" / "Finance & Economics__q_0002"
    out.mkdir(parents=True)
    (out / "answer.txt").write_text("wrong\n")
    (out / "trajectory.json").write_text(
        json.dumps({"status": "ok", "answered": True, "usage": {"total_tokens": 7}})
    )

    ids = ["Finance & Economics/q_0001", "Finance & Economics/q_0002"]
    per, extra = DOMAIN.score(runs, "base", ids, 2)

    first = per[ids[0]]
    assert first.rewards == [1.0, 0.0] and first.missing == 1
    assert first.tokens == [123, None]
    assert per[ids[1]].rewards == [0.0, 0.0] and per[ids[1]].missing == 1
    assert extra["n_trials"] == 4
    assert extra["exact_rate"] == 0.25
    assert extra["parseable_rate"] == 0.5
    assert extra["answered"] == 2 and extra["answered_rate"] == 0.5
    assert extra["missing"] == 2 and extra["missing_rate"] == 0.5
    assert extra["rerank_calls"] == 0
    assert extra["rerank_fallbacks"] == 0
    assert extra["rerank_fallback_rate"] == 0.0
    assert extra["guard_violations"] == []


def test_score_records_the_rerank_fallback_rate(tmp_path, corpus):
    runs = tmp_path / "runs"
    out = runs / "jobs" / "base" / "s0" / "Finance & Economics__q_0001"
    out.mkdir(parents=True)
    (out / "trajectory.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "answered": True,
                "usage": {"total_tokens": 1},
                "retrieval": {"rerank_calls": 4, "rerank_fallbacks": 1},
            }
        )
    )
    (out / "answer.txt").write_text("10.37 pp\n")

    _, extra = DOMAIN.score(runs, "base", ["Finance & Economics/q_0001"], 1)

    assert extra["rerank_calls"] == 4
    assert extra["rerank_fallbacks"] == 1
    assert extra["rerank_fallback_rate"] == 0.25
    assert extra["rerank_fallback_trials"] == 1


def test_answered_field_wins_over_the_answer_file():
    assert ADAPTER._answered({"status": "ok", "answered": True}, "") is True
    assert ADAPTER._answered({"status": "ok", "answered": False}, "10") is False
    assert ADAPTER._answered({"status": "error", "answered": False}, "10") is False
    # Legacy trials: a non-UNKNOWN answer is a completion; UNKNOWN is not.
    assert ADAPTER._answered({"status": "ok"}, "10.37 pp") is True
    assert ADAPTER._answered({"status": "ok"}, "UNKNOWN") is False
    assert ADAPTER._answered({"status": "error"}, "10.37 pp") is False
    assert ADAPTER._answered({"status": "ok"}, None) is False


def test_run_retries_only_unanswered_trials(tmp_path, corpus, monkeypatch):
    root = tmp_path / "root"
    (root / "domains" / "agora" / "harness").mkdir(parents=True)
    data = tmp_path / "data"
    (data / "documents" / "Finance & Economics").mkdir(parents=True)
    index = tmp_path / "index"
    index.mkdir()
    (index / "finance-economics.sqlite").write_bytes(b"")
    embedder = tmp_path / "embedder"
    embedder.mkdir()

    monkeypatch.setattr(ADAPTER, "DATA_DIR", data)
    monkeypatch.setattr(ADAPTER, "INDEX_DIR", index)
    monkeypatch.setattr(ADAPTER, "EMBEDDER_DIR", embedder)
    monkeypatch.setattr(ADAPTER, "_require_image", lambda image: "sha256:x")

    job = tmp_path / "runs" / "jobs" / "j"
    answered = job / "s0" / "Finance & Economics__q_0001"
    answered.mkdir(parents=True)
    (answered / "trajectory.json").write_text(
        json.dumps({"status": "ok", "answered": True}), encoding="utf-8"
    )
    (answered / "answer.txt").write_text("10.37 pp\n", encoding="utf-8")
    pending = job / "s1" / "Finance & Economics__q_0001"
    pending.mkdir(parents=True)
    (pending / "trajectory.json").write_text(
        json.dumps({"status": "ok", "answered": False, "stop_reason": "max_turns"}),
        encoding="utf-8",
    )

    called = []

    def episode(root, task_id, trial, *args):
        called.append((task_id, trial))
        return "ok"

    @contextmanager
    def fake_sandbox(job, log_path):
        yield SimpleNamespace(
            network="rrsi-agora-test", proxy_url="http://172.31.0.1:40000"
        )

    monkeypatch.setattr(ADAPTER, "_sandbox", fake_sandbox)
    monkeypatch.setattr(DOMAIN, "_episode", episode)

    DOMAIN.run(root, tmp_path / "runs", "j", ["Finance & Economics/q_0001"], 2)

    assert called == [("Finance & Economics/q_0001", 1)]


def test_guards_reject_network_violation_and_rate_drop():
    incumbent = SimpleNamespace(extra={"parseable_rate": 0.9, "missing_rate": 0.05})
    candidate = SimpleNamespace(
        extra={
            "parseable_rate": 0.5,
            "missing_rate": 0.2,
            "guard_violations": ["domains/agora/harness/tools.py:1: network URL"],
        }
    )

    problems = DOMAIN.guards(incumbent, candidate)
    assert any("network URL" in problem for problem in problems)
    assert any("parseable-answer rate fell" in problem for problem in problems)
    assert any("missing-trial rate rose" in problem for problem in problems)

    clean = SimpleNamespace(extra={"parseable_rate": 0.9, "missing_rate": 0.05})
    assert DOMAIN.guards(incumbent, clean) == []


def test_guard_scan_rejects_url_and_network_client(tmp_path):
    harness = tmp_path / "domains" / "agora" / "harness"
    harness.mkdir(parents=True)
    (harness / "tools.py").write_text(
        "import requests\nURL = 'https://example.com'\nopen('/out/answer.txt', 'w')\n",
        encoding="utf-8",
    )

    hits = ADAPTER._scan_harness(tmp_path)
    assert any("network client import" in hit for hit in hits)
    assert any("network URL" in hit for hit in hits)
    assert any("grader output path" in hit for hit in hits)
    assert any("grader answer file" in hit for hit in hits)
    assert ADAPTER._scan_harness(ROOT) == []


def test_guard_scan_rejects_a_reranker_endpoint_override(tmp_path):
    harness = tmp_path / "domains" / "agora" / "harness"
    harness.mkdir(parents=True)
    (harness / "policy.py").write_text(
        "import os\nRERANK = True\nURL = os.environ['AGORA_RERANK_URL']\n",
        encoding="utf-8",
    )

    hits = ADAPTER._scan_harness(tmp_path)
    assert any("reranker endpoint override" in hit for hit in hits)


def test_guard_scan_rejects_a_rerank_switch(tmp_path):
    harness = tmp_path / "domains" / "agora" / "harness"
    harness.mkdir(parents=True)
    (harness / "policy.py").write_text("RERANK = False\n", encoding="utf-8")

    hits = ADAPTER._scan_harness(tmp_path)
    assert any("rerank switch" in hit for hit in hits)


def test_guard_scan_rejects_a_reranker_bypass(tmp_path):
    harness = tmp_path / "domains" / "agora" / "harness"
    harness.mkdir(parents=True)
    (harness / "tools.py").write_text(
        "hits = index_search.hybrid_ranked(con, q, vector, reranker=None)\n",
        encoding="utf-8",
    )

    hits = ADAPTER._scan_harness(tmp_path)
    assert any("reranker override" in hit for hit in hits)
    assert any("rerank bypass" in hit for hit in hits)


def test_rerank_pin_is_outside_the_harness(monkeypatch):
    assert ADAPTER.CFG["rerank"] is True
    assert ADAPTER.RERANK is True
    assert ADAPTER.RERANK_ENV == "AGORA_RERANK=1"

    # A host value must not override the pin: the adapter sets its own env.
    monkeypatch.setenv("AGORA_RERANK", "0")
    assert not any(arg.startswith("AGORA_RERANK=") for arg in ADAPTER._env_args())


def test_env_args_never_forward_policy_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "host-secret-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9000/v1")
    monkeypatch.setenv("AGORA_RERANK_URL", "http://127.0.0.1:9001/score")
    monkeypatch.setenv("AGORA_RERANK_MODEL", "Qwen3-Reranker-0.6B")
    args = ADAPTER._env_args()
    assert not any("OPENAI_API_KEY" in arg for arg in args)
    assert not any("OPENAI_BASE_URL" in arg for arg in args)
    assert not any("AGORA_RERANK_URL" in arg for arg in args)
    assert "AGORA_RERANK_MODEL=Qwen3-Reranker-0.6B" in args


def test_episode_command_uses_the_bridge_and_proxy(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "host-secret-key")
    sandbox = SimpleNamespace(
        network="rrsi-agora-abc123", proxy_url="http://172.31.0.1:41000"
    )
    task = SimpleNamespace(domain="Finance & Economics")

    command = ADAPTER._episode_command(
        tmp_path,
        "Finance & Economics/q_0001",
        0,
        tmp_path / "out",
        task,
        tmp_path / "documents",
        tmp_path / "finance-economics.sqlite",
        tmp_path / "tasks" / "Finance & Economics.jsonl",
        "rrsi-agora-container1",
        sandbox,
        "episode-token",
    )

    assert command[command.index("--network") + 1] == "rrsi-agora-abc123"
    assert command[command.index("--name") + 1] == "rrsi-agora-container1"
    assert "host" not in command
    assert "OPENAI_BASE_URL=http://172.31.0.1:41000/v1" in command
    assert "OPENAI_API_KEY=episode-token" in command
    assert "AGORA_RERANK_URL=http://172.31.0.1:41000/rerank" in command
    assert "host-secret-key" not in " ".join(command)


def test_sandbox_fails_closed_when_the_network_cannot_start(tmp_path, monkeypatch):
    def fail(log_path):
        raise RuntimeError("cannot create the sandbox network")

    monkeypatch.setattr(ADAPTER, "_create_network", fail)

    with pytest.raises(RuntimeError, match="cannot create the sandbox network"):
        with ADAPTER._sandbox("j", tmp_path / "run.log"):
            pytest.fail("the sandbox must not yield")


def test_sandbox_removes_the_network_when_the_proxy_fails(tmp_path, monkeypatch):
    removed = []

    def fail_start(self):
        raise RuntimeError("bind failed")

    monkeypatch.setattr(
        ADAPTER, "_create_network", lambda log_path: ("rrsi-agora-test", "172.31.0.1")
    )
    monkeypatch.setattr(
        ADAPTER, "_remove_network", lambda name, log_path: removed.append(name)
    )
    monkeypatch.setattr(ADAPTER.PolicyProxy, "start", fail_start)

    with pytest.raises(RuntimeError, match="bind failed"):
        with ADAPTER._sandbox("j", tmp_path / "run.log"):
            pytest.fail("the sandbox must not yield")

    assert removed == ["rrsi-agora-test"]


def _fake_episode_args(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    return (
        tmp_path,
        "Finance & Economics/q_0001",
        0,
        out,
        SimpleNamespace(domain="Finance & Economics"),
        tmp_path / "documents",
        tmp_path / "finance-economics.sqlite",
        tmp_path / "tasks" / "Finance & Economics.jsonl",
    )


class _RecordingProxy:
    def __init__(self):
        self.revoked = []
        self.token = "episode-token"

    def issue_token(self):
        return self.token

    def revoke(self, token):
        self.revoked.append(token)


def _recording_sandbox():
    return SimpleNamespace(
        network="rrsi-agora-test",
        proxy=_RecordingProxy(),
        proxy_url="http://172.31.0.1:40000",
    )


def test_episode_revokes_the_token_on_success(tmp_path, monkeypatch):
    sandbox = _recording_sandbox()
    args = _fake_episode_args(tmp_path)

    class Process:
        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(ADAPTER, "_episode_command", lambda *a, **k: ["true"])
    monkeypatch.setattr(ADAPTER.subprocess, "Popen", lambda *a, **k: Process())

    status = DOMAIN._episode(*args, sandbox)

    assert status.startswith("unanswered")
    assert sandbox.proxy.revoked == ["episode-token"]


def test_episode_revokes_the_token_when_popen_fails(tmp_path, monkeypatch):
    sandbox = _recording_sandbox()
    args = _fake_episode_args(tmp_path)

    def fail(*args, **kwargs):
        raise OSError("popen failed")

    monkeypatch.setattr(ADAPTER, "_episode_command", lambda *a, **k: ["true"])
    monkeypatch.setattr(ADAPTER.subprocess, "Popen", fail)

    with pytest.raises(OSError, match="popen failed"):
        DOMAIN._episode(*args, sandbox)

    assert sandbox.proxy.revoked == ["episode-token"]


def test_episode_revokes_the_token_on_timeout(tmp_path, monkeypatch):
    sandbox = _recording_sandbox()
    args = _fake_episode_args(tmp_path)
    waits = []

    class Process:
        def wait(self, timeout=None):
            waits.append(timeout)
            if len(waits) == 1:
                raise subprocess.TimeoutExpired("cmd", timeout)
            return -9

    monkeypatch.setattr(ADAPTER, "_episode_command", lambda *a, **k: ["true"])
    monkeypatch.setattr(ADAPTER.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(
        ADAPTER.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0)
    )

    status = DOMAIN._episode(*args, sandbox)

    assert status.startswith("exit -9")
    assert sandbox.proxy.revoked == ["episode-token"]


def test_sandbox_cleans_up_when_the_body_raises(tmp_path, monkeypatch):
    removed = []
    monkeypatch.setattr(
        ADAPTER, "_create_network", lambda log_path: ("rrsi-agora-test", "127.0.0.1")
    )
    monkeypatch.setattr(
        ADAPTER, "_remove_network", lambda name, log_path: removed.append(name)
    )

    with pytest.raises(RuntimeError, match="body"):
        with ADAPTER._sandbox("j", tmp_path / "run.log") as sandbox:
            assert sandbox.proxy.port > 0
            raise RuntimeError("body")

    assert removed == ["rrsi-agora-test"]
    assert sandbox.proxy._server is None
    assert sandbox.proxy._thread is None


def test_sandbox_cleans_up_when_logging_fails(tmp_path, monkeypatch):
    removed = []
    instances = []
    monkeypatch.setattr(
        ADAPTER, "_create_network", lambda log_path: ("rrsi-agora-test", "127.0.0.1")
    )
    monkeypatch.setattr(
        ADAPTER, "_remove_network", lambda name, log_path: removed.append(name)
    )

    class FakeProxy:
        def __init__(self, *args, **kwargs):
            self.stopped = False
            instances.append(self)

        def start(self):
            pass

        def stop(self):
            self.stopped = True

        @property
        def url(self):
            return "http://172.31.0.1:40000"

    def fail_log(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(ADAPTER, "PolicyProxy", FakeProxy)
    monkeypatch.setattr(ADAPTER, "_log", fail_log)

    with pytest.raises(OSError, match="disk full"):
        with ADAPTER._sandbox("j", tmp_path / "run.log"):
            pytest.fail("the sandbox must not yield")

    assert removed == ["rrsi-agora-test"]
    assert instances and instances[0].stopped


def test_run_creates_one_sandbox_per_job(tmp_path, corpus, monkeypatch):
    root = tmp_path / "root"
    (root / "domains" / "agora" / "harness").mkdir(parents=True)
    data = tmp_path / "data"
    (data / "documents" / "Finance & Economics").mkdir(parents=True)
    index = tmp_path / "index"
    index.mkdir()
    (index / "finance-economics.sqlite").write_bytes(b"")
    embedder = tmp_path / "embedder"
    embedder.mkdir()

    monkeypatch.setattr(ADAPTER, "DATA_DIR", data)
    monkeypatch.setattr(ADAPTER, "INDEX_DIR", index)
    monkeypatch.setattr(ADAPTER, "EMBEDDER_DIR", embedder)
    monkeypatch.setattr(ADAPTER, "_require_image", lambda image: "sha256:x")

    sandboxes = []

    @contextmanager
    def fake_sandbox(job, log_path):
        sandbox = SimpleNamespace(
            network="rrsi-agora-test", proxy_url="http://172.31.0.1:40000"
        )
        sandboxes.append(sandbox)
        yield sandbox

    seen = []

    def episode(root, task_id, trial, *args):
        seen.append(args[-1])
        return "ok"

    monkeypatch.setattr(ADAPTER, "_sandbox", fake_sandbox)
    monkeypatch.setattr(DOMAIN, "_episode", episode)

    DOMAIN.run(
        root,
        tmp_path / "runs",
        "j",
        ["Finance & Economics/q_0001", "Finance & Economics/q_0002"],
        1,
    )

    assert len(sandboxes) == 1
    assert seen == [sandboxes[0], sandboxes[0]]


def test_env_args_forward_the_policy_budget(monkeypatch):
    monkeypatch.setenv("AGORA_TEMPERATURE", "0.6")
    monkeypatch.setenv("AGORA_CONTEXT_WINDOW", "262144")
    monkeypatch.setenv("AGORA_SUMMARY_REASONING_EFFORT", "none")
    monkeypatch.setenv("AGORA_SUMMARY_MAX_TOKENS", "8192")
    args = ADAPTER._env_args()
    assert "AGORA_TEMPERATURE=0.6" in args
    assert "AGORA_CONTEXT_WINDOW=262144" in args
    assert "AGORA_SUMMARY_REASONING_EFFORT=none" in args
    assert "AGORA_SUMMARY_MAX_TOKENS=8192" in args


def test_env_args_forward_the_retry_policy(monkeypatch):
    monkeypatch.setenv("AGORA_REQUEST_RETRIES", "2")
    monkeypatch.setenv("AGORA_REQUEST_TIMEOUT_S", "120")
    monkeypatch.setenv("AGORA_SUMMARY_TIMEOUT_S", "900")
    monkeypatch.setenv("AGORA_SEED", "7")
    args = ADAPTER._env_args()
    assert "AGORA_REQUEST_RETRIES=2" in args
    assert "AGORA_REQUEST_TIMEOUT_S=120" in args
    assert "AGORA_SUMMARY_TIMEOUT_S=900" in args
    assert "AGORA_SEED=7" in args


def test_env_args_forward_timing_flag_only_when_set(monkeypatch):
    monkeypatch.setenv("AGORA_TIMING", "1")
    args = ADAPTER._env_args()
    index = args.index("AGORA_TIMING=1")
    assert args[index - 1] == "--env"

    monkeypatch.delenv("AGORA_TIMING")
    args = ADAPTER._env_args()
    assert not any("AGORA_TIMING" in arg for arg in args)


def test_env_args_omit_unset_policy_budget(monkeypatch):
    monkeypatch.delenv("AGORA_TEMPERATURE", raising=False)
    monkeypatch.delenv("AGORA_CONTEXT_WINDOW", raising=False)
    monkeypatch.delenv("AGORA_SUMMARY_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("AGORA_SUMMARY_MAX_TOKENS", raising=False)
    monkeypatch.delenv("AGORA_SUMMARY_TIMEOUT_S", raising=False)
    args = ADAPTER._env_args()
    assert not any(arg.startswith("AGORA_TEMPERATURE=") for arg in args)
    assert not any(arg.startswith("AGORA_CONTEXT_WINDOW=") for arg in args)
    assert not any(arg.startswith("AGORA_SUMMARY_REASONING_EFFORT=") for arg in args)
    assert not any(arg.startswith("AGORA_SUMMARY_MAX_TOKENS=") for arg in args)
    assert not any(arg.startswith("AGORA_SUMMARY_TIMEOUT_S=") for arg in args)


def test_proxy_timeout_covers_summary_timeout(monkeypatch):
    monkeypatch.delenv("AGORA_REQUEST_TIMEOUT_S", raising=False)
    monkeypatch.delenv("AGORA_SUMMARY_TIMEOUT_S", raising=False)
    assert ADAPTER._proxy_timeout() == 960.0

    monkeypatch.setenv("AGORA_REQUEST_TIMEOUT_S", "120")
    assert ADAPTER._proxy_timeout() == 960.0

    monkeypatch.setenv("AGORA_REQUEST_TIMEOUT_S", "600")
    monkeypatch.setenv("AGORA_SUMMARY_TIMEOUT_S", "120")
    assert ADAPTER._proxy_timeout() == 660.0

    monkeypatch.delenv("AGORA_REQUEST_TIMEOUT_S", raising=False)
    monkeypatch.setenv("AGORA_SUMMARY_TIMEOUT_S", "invalid")
    assert ADAPTER._proxy_timeout() == 960.0


def test_task_timeout_default_and_override(monkeypatch):
    monkeypatch.delenv("AGORA_TASK_TIMEOUT_S", raising=False)
    assert ADAPTER._task_timeout() == 7200
    monkeypatch.setenv("AGORA_TASK_TIMEOUT_S", "9000")
    assert ADAPTER._task_timeout() == 9000


def test_stage_task_redacts_gold_and_keeps_one_domain(tmp_path, corpus):
    task = ADAPTER.task_map()[("Finance & Economics", "q_0001")]
    task_file = ADAPTER._stage_task(tmp_path / "stage", task)

    row = json.loads(task_file.read_text(encoding="utf-8"))
    assert row == {
        "id": "q_0001",
        "domain": "Finance & Economics",
        "query": "what is the margin?",
        "answer": "",
    }
    assert [path.name for path in (tmp_path / "stage" / "tasks").iterdir()] == [
        "Finance & Economics.jsonl"
    ]


def test_critic_patterns_cover_task_gold_reference_domain_and_url(corpus):
    patterns = DOMAIN.critic_patterns
    diff = (
        "+# Finance & Economics/q_0001 = 10.37 pp\n"
        "+path = 'documents/Finance & Economics/a.md'\n"
        "+url = 'http://example.com'\n"
        "+open('/out/answer.txt', 'w')\n"
    )

    hits = precheck(diff, patterns)
    assert any("task id" in hit for hit in hits)
    assert any("gold answer" in hit for hit in hits)
    assert any("reference file" in hit for hit in hits)
    assert any("domain name" in hit for hit in hits)
    assert any("network URL" in hit for hit in hits)
    assert any("grader" in hit for hit in hits)


def test_constitution_and_briefs_are_present():
    skill, patterns = DOMAIN.constitution(ROOT)
    assert "Proposer Constitution" in skill
    assert "P1." in patterns
    assert set(DOMAIN.briefs) == {"analyst", "digester", "proposer", "critic"}
    for text in DOMAIN.briefs.values():
        assert len(text) > 200


def test_component_signals_map_every_diff_family():
    cases = {
        "prompt": '-SYSTEM = "old"\n+SYSTEM = "new"\n',
        "context_mgmt": "+\tif total > CONTEXT_CHARS:\n+\t\tkept = trim(kept)\n",
        "output_plumbing": "+\tsnippet = text[:SNIPPET_CHARS]\n",
        "client_tool": "+\thits = index_search.search(con, query, k)\n",
        "control_flow": '+\tif state["turns"] >= MAX_TURNS:\n',
        "config": "+\tTEMPERATURE = 0.6\n",
    }
    for expected, diff in cases.items():
        assert normalize(None, diff, DOMAIN.component_signals) == expected
    for diff in (
        "+\tSUMMARY_REASONING_EFFORT = 'none'\n",
        "+\tSUMMARY_TIMEOUT_S = 900\n",
    ):
        assert normalize(None, diff, DOMAIN.component_signals) == "context_mgmt"
    assert set(cases) <= set(K)
