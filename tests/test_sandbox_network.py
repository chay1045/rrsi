"""Issue #39: the Docker-gated bridge contract.

Runs only when Docker and the sandbox image are present; skips otherwise. The
test proves three acceptance claims with the real image:

* the container environment holds the episode token, not the host policy key;
* the proxy answers on the bridge gateway while an arbitrary host is unreachable;
* the proxy forwards a valid `/v1/*` request with the host key and rejects a
  request without the token.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import stub_upstream  # noqa: E402
from rrsi.domain import load_domain  # noqa: E402

DOMAIN = load_domain("agora")
ADAPTER = sys.modules["domains.agora.adapter"]

IMAGE = ADAPTER.CFG["sandbox_image"]
HOST_KEY = "host-policy-key-e2e"


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    return (
        subprocess.run(
            ["docker", "image", "inspect", IMAGE],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


pytestmark = pytest.mark.skipif(
    not _docker_ready(), reason=f"Docker or the {IMAGE} image is missing"
)

CONTAINER_SCRIPT = f"""
import errno
import json
import os
import urllib.error
import urllib.request

env = open("/proc/1/environ", "rb").read().decode("utf-8", "replace")
assert {HOST_KEY!r} not in env, "host key leaked into /proc/1/environ"

base = os.environ["OPENAI_BASE_URL"].rsplit("/v1", 1)[0]


def post(path, body, token=None):
    headers = {{"Content-Type": "application/json"}}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


assert post("/v1/chat/completions", {{}})[0] == 401
assert post("/v1/chat/completions", {{}}, os.environ["OPENAI_API_KEY"])[0] == 200
assert post(
    "/rerank", {{"model": "m", "queries": "q", "documents": ["a"]}}
)[0] == 200

try:
    urllib.request.urlopen("http://1.1.1.1", timeout=5)
except urllib.error.URLError as exc:
    reason = exc.reason
    if isinstance(reason, OSError):
        assert reason.errno == errno.ENETUNREACH, reason
    else:
        assert "Network is unreachable" in str(reason), reason
except OSError as exc:
    assert exc.errno == errno.ENETUNREACH, exc
else:
    raise AssertionError("the container reached an arbitrary host")

print("sandbox-ok")
"""


def _serve(handler) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_internal_bridge_blocks_egress_and_reaches_the_proxy(tmp_path):
    stub_upstream.StubPolicyHandler.calls = []
    stub_upstream.StubPolicyHandler.chat_count = 0
    stub_upstream.StubPolicyHandler.fail_status = 0
    stub_upstream.StubRerankHandler.calls = []
    policy = _serve(stub_upstream.StubPolicyHandler)
    rerank = _serve(stub_upstream.StubRerankHandler)
    log = tmp_path / "network.log"
    network, gateway = ADAPTER._create_network(log)
    proxy = ADAPTER.PolicyProxy(
        gateway,
        f"http://127.0.0.1:{policy.server_address[1]}/v1",
        f"http://127.0.0.1:{rerank.server_address[1]}/score",
        HOST_KEY,
        10.0,
    )
    proxy.start()
    token = proxy.issue_token()
    try:
        result = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--init",
                "--pull",
                "never",
                "--network",
                network,
                "--env",
                f"OPENAI_BASE_URL={proxy.url}/v1",
                "--env",
                f"OPENAI_API_KEY={token}",
                "--env",
                f"AGORA_RERANK_URL={proxy.url}/rerank",
                IMAGE,
                "python",
                "-c",
                CONTAINER_SCRIPT,
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "sandbox-ok" in result.stdout
        call = stub_upstream.StubPolicyHandler.calls[-1]
        assert call["headers"]["Authorization"] == f"Bearer {HOST_KEY}"
        assert token not in call["headers"]["Authorization"]
    finally:
        proxy.revoke(token)
        proxy.stop()
        ADAPTER._remove_network(network, log)
        policy.shutdown()
        policy.server_close()
        rerank.shutdown()
        rerank.server_close()
