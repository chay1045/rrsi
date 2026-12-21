"""Issue #39: the host policy proxy contract, loopback only, no Docker."""

from __future__ import annotations

import http.client
import json
import select
import socket
import struct
import sys
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

ROOT = Path(__file__).resolve().parents[1]
AGORA = ROOT / "domains" / "agora"
sys.path.insert(0, str(AGORA))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import proxy  # noqa: E402
import stub_upstream  # noqa: E402

HOST_KEY = "host-policy-key"


def _serve(handler) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _post(url: str, body: bytes, token: str | None = None) -> tuple[int, bytes]:
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, data=body, headers=headers, method="POST")
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _raw(port: int, payload: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(payload)
        chunks = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    return b"".join(chunks)


class StreamingPolicyHandler(BaseHTTPRequestHandler):
    """Chunked SSE upstream that pauses between events."""

    protocol_version = "HTTP/1.1"
    first_event = b"data: first\n\n"
    second_event = b"data: second\n\n"
    calls: list[dict] = []
    release = threading.Event()

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        length = int(self.headers.get("Content-Length") or 0)
        if length > 0:
            self.rfile.read(length)
        type(self).calls.append({"path": self.path, "headers": dict(self.headers)})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self._chunk(type(self).first_event)
        type(self).release.wait(timeout=5)
        self._chunk(type(self).second_event)
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):x}\r\n".encode("ascii"))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def stream_upstream():
    StreamingPolicyHandler.calls = []
    StreamingPolicyHandler.release = threading.Event()
    server = _serve(StreamingPolicyHandler)
    try:
        yield server
    finally:
        StreamingPolicyHandler.release.set()
        server.shutdown()
        server.server_close()


@pytest.fixture
def policy_upstream():
    stub_upstream.StubPolicyHandler.calls = []
    stub_upstream.StubPolicyHandler.chat_count = 0
    stub_upstream.StubPolicyHandler.fail_status = 0
    server = _serve(stub_upstream.StubPolicyHandler)
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def rerank_upstream():
    stub_upstream.StubRerankHandler.calls = []
    server = _serve(stub_upstream.StubRerankHandler)
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/score"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def proxy_server(policy_upstream, rerank_upstream):
    instance = proxy.PolicyProxy(
        "127.0.0.1", policy_upstream, rerank_upstream, HOST_KEY, 5.0
    )
    instance.start()
    try:
        yield instance
    finally:
        instance.stop()


@pytest.fixture
def stream_proxy(stream_upstream, rerank_upstream):
    port = stream_upstream.server_address[1]
    instance = proxy.PolicyProxy(
        "127.0.0.1",
        f"http://127.0.0.1:{port}/v1",
        rerank_upstream,
        HOST_KEY,
        5.0,
    )
    instance.start()
    try:
        yield instance
    finally:
        instance.stop()


@pytest.fixture
def token(proxy_server) -> str:
    return proxy_server.issue_token()


def test_v1_requires_a_bearer_token(proxy_server):
    url = proxy_server.url + "/v1/chat/completions"
    assert _post(url, b"{}")[0] == 401
    assert _post(url, b"{}", token="wrong")[0] == 401


def test_valid_token_forwards_with_the_host_key(proxy_server, token):
    status, data = _post(
        proxy_server.url + "/v1/chat/completions", b'{"messages": []}', token=token
    )
    assert status == 200
    assert json.loads(data)["choices"][0]["message"]["tool_calls"]
    call = stub_upstream.StubPolicyHandler.calls[-1]
    assert call["path"] == "/v1/chat/completions"
    assert call["body"] == {"messages": []}
    assert call["headers"]["Authorization"] == f"Bearer {HOST_KEY}"
    assert token not in json.dumps(call["headers"])


@pytest.mark.parametrize("status_code", [302, 422, 500])
def test_upstream_errors_and_redirects_are_relayed(proxy_server, token, status_code):
    stub_upstream.StubPolicyHandler.fail_status = status_code
    status, data = _post(proxy_server.url + "/v1/chat/completions", b"{}", token=token)
    assert status == status_code
    assert json.loads(data) == {"error": "stub failure"}


def test_redirects_are_not_followed(proxy_server, token):
    followed = []

    class Followed(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            followed.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    second = _serve(Followed)
    try:
        stub_upstream.StubPolicyHandler.fail_status = 302
        stub_upstream.StubPolicyHandler.redirect_to = (
            f"http://127.0.0.1:{second.server_address[1]}/stolen"
        )
        status, _ = _post(proxy_server.url + "/v1/chat/completions", b"{}", token=token)
    finally:
        stub_upstream.StubPolicyHandler.redirect_to = None
        second.shutdown()
        second.server_close()
    assert status == 302
    assert followed == []


def test_host_proxy_environment_is_ignored(
    policy_upstream, rerank_upstream, monkeypatch
):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    instance = proxy.PolicyProxy(
        "127.0.0.1", policy_upstream, rerank_upstream, HOST_KEY, 5.0
    )
    instance.start()
    try:
        token = instance.issue_token()
        status, _ = _post(instance.url + "/v1/chat/completions", b"{}", token=token)
    finally:
        instance.stop()
    assert status == 200


def test_tokenize_is_open_and_maps_to_the_policy_root(proxy_server):
    status, data = _post(proxy_server.url + "/tokenize", b"{}")
    assert status == 200
    assert json.loads(data) == {"count": 1000}
    assert stub_upstream.StubPolicyHandler.calls[-1]["path"] == "/tokenize"


def test_rerank_forwards_to_the_configured_score_url(proxy_server):
    body = json.dumps({"model": "m", "queries": "q", "documents": ["a", "b"]}).encode()
    status, data = _post(proxy_server.url + "/rerank", body)
    assert status == 200
    assert json.loads(data)["data"] == [
        {"index": 0, "score": 2.0},
        {"index": 1, "score": 1.0},
    ]
    call = stub_upstream.StubRerankHandler.calls[-1]
    assert call["path"] == "/score"
    assert call["body"]["documents"] == ["a", "b"]
    assert "Authorization" not in call["headers"]


def test_unknown_paths_return_404(proxy_server):
    assert _post(proxy_server.url + "/health", b"{}")[0] == 404


def test_empty_v1_rest_returns_404(proxy_server, token):
    assert _post(proxy_server.url + "/v1/", b"{}", token=token)[0] == 404


def test_non_ascii_bearer_returns_401(proxy_server):
    payload = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Authorization: Bearer \xff\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: 2\r\n\r\n{}"
    )
    assert b" 401 " in _raw(proxy_server.port, payload)


def test_invalid_target_returns_400(proxy_server):
    # An absolute-form target reaches urlsplit() unchanged and raises there.
    payload = (
        b"POST http://[::1/ HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}"
    )
    assert b" 400 " in _raw(proxy_server.port, payload)


def test_non_ascii_path_returns_400(proxy_server):
    payload = (
        b"POST /v1/\x80 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}"
    )
    assert b" 400 " in _raw(proxy_server.port, payload)


def test_encoded_path_traversal_returns_400(proxy_server):
    payload = (
        b"POST /v1/%2e%2e/admin HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: 2\r\n\r\n{}"
    )
    assert b" 400 " in _raw(proxy_server.port, payload)


def test_absolute_form_url_returns_400(proxy_server):
    payload = (
        b"POST http://example.com/v1/chat/completions HTTP/1.1\r\n"
        b"Host: example.com\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: 2\r\n\r\n{}"
    )
    assert b" 400 " in _raw(proxy_server.port, payload)


@pytest.mark.parametrize("method", ["GET", "PUT"])
def test_other_methods_return_405(proxy_server, method):
    request = Request(proxy_server.url + "/v1/chat/completions", method=method)
    with pytest.raises(urllib.error.HTTPError) as info:
        urlopen(request, timeout=5)
    assert info.value.code == 405


def test_connect_returns_405(proxy_server):
    payload = b"CONNECT example.com:443 HTTP/1.1\r\nHost: example.com:443\r\n\r\n"
    assert b" 405 " in _raw(proxy_server.port, payload)


def test_trace_returns_405(proxy_server):
    payload = b"TRACE / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
    assert b" 405 " in _raw(proxy_server.port, payload)


def test_body_over_the_limit_returns_413_without_reading(proxy_server):
    payload = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        + f"Content-Length: {proxy.MAX_BODY_BYTES + 1}\r\n\r\n".encode()
    )
    assert b" 413 " in _raw(proxy_server.port, payload)


def test_stalled_request_body_times_out(proxy_server, token):
    proxy_server.client_timeout_s = 0.1
    payload = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Authorization: Bearer " + token.encode() + b"\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: 10\r\n\r\n{}"
    )
    with socket.create_connection(("127.0.0.1", proxy_server.port), timeout=5) as sock:
        sock.sendall(payload)
        sock.settimeout(5)
        data = sock.recv(4096)
    assert b" 408 " in data


def test_revoked_token_returns_401(proxy_server):
    revoked = proxy_server.issue_token()
    proxy_server.revoke(revoked)
    url = proxy_server.url + "/v1/chat/completions"
    assert _post(url, b"{}", token=revoked)[0] == 401


def test_logs_never_contain_the_token_or_host_key(proxy_server, token, capsys):
    url = proxy_server.url + "/v1/chat/completions"
    assert _post(url, b"{}", token=token)[0] == 200
    assert _post(url, b"{}", token="wrong")[0] == 401
    captured = capsys.readouterr()
    assert token not in captured.out + captured.err
    assert HOST_KEY not in captured.out + captured.err


def test_connection_cap_is_bounded(proxy_server):
    assert proxy.MAX_CONNECTIONS > 0
    assert isinstance(proxy_server._server._slots, threading.BoundedSemaphore)


def test_connection_cap_rejects_excess_and_stop_returns(
    policy_upstream, rerank_upstream, monkeypatch
):
    monkeypatch.setattr(proxy, "MAX_CONNECTIONS", 2)
    instance = proxy.PolicyProxy(
        "127.0.0.1", policy_upstream, rerank_upstream, HOST_KEY, 5.0
    )
    instance.client_timeout_s = 0.3
    instance.body_timeout_s = 0.3
    instance.start()
    token = instance.issue_token()
    held = []
    try:
        for _ in range(2):
            sock = socket.create_connection(("127.0.0.1", instance.port), timeout=5)
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Authorization: Bearer " + token.encode() + b"\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: 10\r\n\r\n{}"
            )
            held.append(sock)
        time.sleep(0.1)
        extra = socket.create_connection(("127.0.0.1", instance.port), timeout=5)
        extra.settimeout(2)
        try:
            data = extra.recv(1024)
        except socket.timeout:
            data = b"timeout"
        finally:
            extra.close()
        assert data == b"" or b" 503 " in data
        started = time.monotonic()
        instance.stop()
        assert time.monotonic() - started < 2.0
    finally:
        for sock in held:
            sock.close()
        instance.stop()


def test_body_deadline_bounds_a_trickle(proxy_server, token):
    proxy_server.client_timeout_s = 10
    proxy_server.body_timeout_s = 0.3
    sock = socket.create_connection(("127.0.0.1", proxy_server.port), timeout=5)
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Authorization: Bearer " + token.encode() + b"\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: 10\r\n\r\n"
    )
    stop = threading.Event()

    def trickle():
        while not stop.is_set():
            try:
                sock.sendall(b"x")
            except OSError:
                return
            stop.wait(0.05)

    thread = threading.Thread(target=trickle, daemon=True)
    thread.start()
    sock.settimeout(5)
    try:
        data = sock.recv(4096)
    finally:
        stop.set()
        thread.join(timeout=1)
        sock.close()
    assert b" 408 " in data


def test_streams_sse_chunks_before_upstream_finishes(stream_proxy, capsys):
    token = stream_proxy.issue_token()
    connection = http.client.HTTPConnection("127.0.0.1", stream_proxy.port, timeout=5)
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            body=b'{"messages": []}',
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Type") == "text/event-stream"
        assert response.getheader("Transfer-Encoding") == "chunked"
        first = b""
        while first != StreamingPolicyHandler.first_event:
            piece = response.read1(65536)
            assert piece
            first += piece
        assert not StreamingPolicyHandler.release.is_set()
        StreamingPolicyHandler.release.set()
        rest = response.read()
    finally:
        StreamingPolicyHandler.release.set()
        connection.close()
    assert first + rest == (
        StreamingPolicyHandler.first_event + StreamingPolicyHandler.second_event
    )
    captured = capsys.readouterr()
    assert token not in captured.out + captured.err
    assert HOST_KEY not in captured.out + captured.err


def test_stream_forwarding_keeps_auth_and_path_allowlist(stream_proxy):
    StreamingPolicyHandler.release.set()
    token = stream_proxy.issue_token()
    base = stream_proxy.url
    assert _post(base + "/v1/chat/completions", b"{}")[0] == 401
    status, data = _post(
        base + "/v1/chat/completions", b'{"messages": []}', token=token
    )
    assert status == 200
    assert data == (
        StreamingPolicyHandler.first_event + StreamingPolicyHandler.second_event
    )
    call = StreamingPolicyHandler.calls[-1]
    assert call["path"] == "/v1/chat/completions"
    assert call["headers"]["Authorization"] == f"Bearer {HOST_KEY}"
    assert token not in json.dumps(call["headers"])
    assert _post(base + "/v2/other", b"{}", token=token)[0] == 404
    request = Request(base + "/v1/chat/completions", method="GET")
    with pytest.raises(urllib.error.HTTPError) as info:
        urlopen(request, timeout=5)
    assert info.value.code == 405


def test_stream_size_cap_aborts_without_unbounded_buffering(stream_proxy, monkeypatch):
    monkeypatch.setattr(proxy, "MAX_BODY_BYTES", 20)
    StreamingPolicyHandler.release.set()
    token = stream_proxy.issue_token()
    payload = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Authorization: Bearer " + token.encode() + b"\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: 2\r\n"
        b"Connection: close\r\n\r\n{}"
    )
    raw = _raw(stream_proxy.port, payload)
    head, _, body = raw.partition(b"\r\n\r\n")
    assert b" 200 " in head
    assert b"Transfer-Encoding: chunked" in head
    assert b"0\r\n\r\n" not in body
    received = b""
    while body:
        size_line, sep, rest = body.partition(b"\r\n")
        if not sep:
            break
        size = int(size_line, 16)
        if size == 0:
            break
        received += rest[:size]
        body = rest[size + 2 :]
    assert received == StreamingPolicyHandler.first_event
    assert len(received) <= proxy.MAX_BODY_BYTES


def test_non_stream_json_response_path_unchanged(proxy_server, token):
    connection = http.client.HTTPConnection("127.0.0.1", proxy_server.port, timeout=5)
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            body=b'{"messages": []}',
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        response = connection.getresponse()
        data = response.read()
        assert response.status == 200
        assert response.getheader("Content-Type") == "application/json"
        assert response.getheader("Transfer-Encoding") is None
        assert response.getheader("Content-Length") == str(len(data))
    finally:
        connection.close()
    assert json.loads(data)["choices"][0]["message"]["tool_calls"]


class DisconnectPolicyHandler(BaseHTTPRequestHandler):
    """Chunked SSE upstream that notices when its client closes."""

    protocol_version = "HTTP/1.1"
    first_event = b"data: first\n\n"
    started = threading.Event()
    closed = threading.Event()

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        if length > 0:
            self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.wfile.write(
            f"{len(self.first_event):x}\r\n".encode("ascii")
            + self.first_event
            + b"\r\n"
        )
        self.wfile.flush()
        type(self).started.set()
        try:
            while not type(self).closed.is_set():
                ready, _, _ = select.select([self.connection], [], [], 0.05)
                if not ready:
                    continue
                if self.connection.recv(1, socket.MSG_PEEK) == b"":
                    break
        except OSError:
            pass
        finally:
            type(self).closed.set()

    def log_message(self, *args) -> None:
        pass


@pytest.mark.parametrize("abort", [False, True])
def test_stream_client_disconnect_closes_upstream(rerank_upstream, abort):
    DisconnectPolicyHandler.started = threading.Event()
    DisconnectPolicyHandler.closed = threading.Event()
    upstream = _serve(DisconnectPolicyHandler)
    instance = proxy.PolicyProxy(
        "127.0.0.1",
        f"http://127.0.0.1:{upstream.server_address[1]}/v1",
        rerank_upstream,
        HOST_KEY,
        5.0,
    )
    instance.start()
    sock = None
    try:
        token = instance.issue_token()
        sock = socket.create_connection(("127.0.0.1", instance.port), timeout=5)
        payload = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Authorization: Bearer " + token.encode() + b"\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: 2\r\n"
            b"Connection: close\r\n\r\n{}"
        )
        sock.sendall(payload)
        assert DisconnectPolicyHandler.started.wait(timeout=2)
        received = b""
        while DisconnectPolicyHandler.first_event not in received:
            piece = sock.recv(4096)
            assert piece
            received += piece
        if abort:
            sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
        sock.close()
        sock = None
        assert DisconnectPolicyHandler.closed.wait(timeout=2)
    finally:
        if sock is not None:
            sock.close()
        instance.stop()
        upstream.shutdown()
        upstream.server_close()


def test_stream_upstream_failure_before_headers_returns_502(rerank_upstream):
    instance = proxy.PolicyProxy(
        "127.0.0.1",
        "http://127.0.0.1:1/v1",
        rerank_upstream,
        HOST_KEY,
        1.0,
    )
    instance.start()
    try:
        token = instance.issue_token()
        status, data = _post(
            instance.url + "/v1/chat/completions",
            b'{"stream": true}',
            token=token,
        )
    finally:
        instance.stop()
    assert status == 502
    assert json.loads(data) == {"error": "upstream unavailable"}


@pytest.mark.parametrize("bind_host", ["0.0.0.0", "::", "8.8.8.8"])
def test_wildcard_and_public_binds_are_rejected(bind_host):
    with pytest.raises(ValueError):
        proxy.PolicyProxy(
            bind_host,
            "http://127.0.0.1:1/v1",
            "http://127.0.0.1:2/score",
            HOST_KEY,
            1.0,
        )
