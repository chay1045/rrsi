"""Host-side policy proxy for one Agora job.

The episode container reaches only the adapter process through an internal
bridge. This listener forwards the three routes the episode needs, so the host
policy key never enters the container:

    POST /v1/<rest>   Authorization: Bearer <episode token>  -> policy base URL
    POST /tokenize    none                                   -> policy root
    POST /rerank      none                                   -> rerank URL

Every other method or path is rejected and the connection is closed. No
request header, token or key is logged.
"""

from __future__ import annotations

import hmac
import http.client
import ipaddress
import os
import secrets
import select
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.request import ProxyHandler, build_opener

MAX_BODY_BYTES = 64 * 1024 * 1024
CLIENT_TIMEOUT_S = 60.0
BODY_TIMEOUT_S = 120.0
MAX_CONNECTIONS = 32

__all__ = [
    "BODY_TIMEOUT_S",
    "CLIENT_TIMEOUT_S",
    "MAX_BODY_BYTES",
    "MAX_CONNECTIONS",
    "PolicyProxy",
]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Make every 3xx an HTTPError so the proxy relays it unchanged."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _LimitedServer(ThreadingHTTPServer):
    """A threaded server with a hard cap on concurrent connections."""

    daemon_threads = True

    def __init__(self, address, handler, limit: int):
        self._slots = threading.BoundedSemaphore(limit)
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        # Never block the accept loop: an excess connection is closed now.
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            self.shutdown_request(request)
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class PolicyProxy:
    """One listener on the bridge gateway; one token set per job."""

    def __init__(
        self,
        bind_host: str,
        policy_url: str,
        rerank_url: str,
        upstream_key: str,
        timeout_s: float,
    ):
        self.bind_host = self._private_host(bind_host)
        self.policy_url = self._http_url(policy_url, "policy_url").rstrip("/")
        self.policy_root = self._root(self.policy_url)
        self.rerank_url = self._http_url(rerank_url, "rerank_url")
        self.upstream_key = upstream_key
        self.timeout_s = float(timeout_s)
        self.client_timeout_s = CLIENT_TIMEOUT_S
        self.body_timeout_s = BODY_TIMEOUT_S
        self._tokens: set[str] = set()
        self._lock = threading.Lock()
        # Ignore http_proxy/https_proxy: the fixed upstream is the only route.
        self._opener = build_opener(ProxyHandler({}), _NoRedirect)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._handler = self._make_handler()

    @staticmethod
    def _private_host(value: str) -> str:
        try:
            address = ipaddress.IPv4Address(value)
        except ValueError as exc:
            raise ValueError(f"bind host must be an IPv4 literal: {value!r}") from exc
        if address.is_unspecified or not (address.is_private or address.is_loopback):
            raise ValueError(f"bind host must be private or loopback: {value!r}")
        return str(address)

    @staticmethod
    def _http_url(value: str, name: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError(f"{name} must be an http(s) URL: {value!r}")
        return value

    @staticmethod
    def _root(url: str) -> str:
        parts = urlsplit(url)
        path = parts.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[: -len("/v1")]
        return urlunsplit((parts.scheme, parts.netloc, path, "", ""))

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("proxy is not running")
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.bind_host}:{self.port}"

    def start(self) -> None:
        if self._server is not None:
            return
        server = _LimitedServer((self.bind_host, 0), self._handler, MAX_CONNECTIONS)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        try:
            thread.start()
        except Exception:
            server.server_close()
            raise
        self._server = server
        self._thread = thread

    def stop(self) -> None:
        server = self._server
        thread = self._thread
        self._server = None
        self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

    def issue_token(self) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._tokens.add(token)
        return token

    def revoke(self, token: str) -> None:
        with self._lock:
            self._tokens.discard(token)

    def _make_handler(self):
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                super().setup()
                # A stalled container must not hold a handler thread forever.
                self.connection.settimeout(proxy.client_timeout_s)

            def __getattr__(self, name):
                # BaseHTTPRequestHandler answers 501 for an unknown method.
                # Every method is a bounded route, so reject it as 405 instead.
                if name.startswith("do_"):
                    return lambda: proxy._method_not_allowed(self)
                raise AttributeError(name)

            def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
                proxy._handle_post(self)

            def do_CONNECT(self) -> None:  # noqa: N802
                proxy._method_not_allowed(self)

            def do_GET(self) -> None:  # noqa: N802
                proxy._method_not_allowed(self)

            def do_HEAD(self) -> None:  # noqa: N802
                proxy._method_not_allowed(self)

            def do_PUT(self) -> None:  # noqa: N802
                proxy._method_not_allowed(self)

            def do_DELETE(self) -> None:  # noqa: N802
                proxy._method_not_allowed(self)

            def do_PATCH(self) -> None:  # noqa: N802
                proxy._method_not_allowed(self)

            def do_OPTIONS(self) -> None:  # noqa: N802
                proxy._method_not_allowed(self)

            def log_message(self, *args) -> None:
                pass

            def log_error(self, *args) -> None:
                pass

        return Handler

    def _handle_post(self, handler: BaseHTTPRequestHandler) -> None:
        raw = handler.headers.get("Content-Length")
        if raw is None:
            self._send(handler, 411, b'{"error": "length required"}', close=True)
            return
        try:
            length = int(raw)
        except ValueError:
            self._send(handler, 400, b'{"error": "invalid length"}', close=True)
            return
        if length < 0:
            self._send(handler, 400, b'{"error": "invalid length"}', close=True)
            return
        if length > MAX_BODY_BYTES:
            self._send(handler, 413, b'{"error": "body too large"}', close=True)
            return
        try:
            target = urlsplit(handler.path)
        except ValueError:
            self._send(handler, 400, b'{"error": "invalid target"}', close=True)
            return
        if target.scheme or target.netloc:
            self._send(handler, 400, b'{"error": "absolute URL rejected"}', close=True)
            return
        path = target.path
        if not path.isascii() or any(ord(char) < 0x20 for char in path):
            self._send(handler, 400, b'{"error": "invalid target"}', close=True)
            return
        if ".." in unquote(path).split("/"):
            self._send(
                handler, 400, b'{"error": "path traversal rejected"}', close=True
            )
            return
        if path.startswith("/v1/") and len(path) > len("/v1/"):
            if not self._authorized(handler):
                return
            url = f"{self.policy_url}/{path[len('/v1/') :]}"
            key = self.upstream_key
        elif path == "/tokenize":
            url = self.policy_root + "/tokenize"
            key = None
        elif path == "/rerank":
            url = self.rerank_url
            key = None
        else:
            self._send(handler, 404, b'{"error": "not found"}', close=True)
            return
        deadline = time.monotonic() + self.body_timeout_s
        parts: list[bytes] = []
        remaining = length
        try:
            while remaining > 0:
                left = deadline - time.monotonic()
                if left <= 0:
                    self._send(
                        handler, 408, b'{"error": "request body timeout"}', close=True
                    )
                    return
                handler.connection.settimeout(
                    max(0.05, min(self.client_timeout_s, left))
                )
                chunk = handler.rfile.read1(min(remaining, 64 * 1024))
                if not chunk:
                    handler.close_connection = True
                    return
                parts.append(chunk)
                remaining -= len(chunk)
        except TimeoutError:
            self._send(handler, 408, b'{"error": "request body timeout"}', close=True)
            return
        except OSError:
            handler.close_connection = True
            return
        finally:
            handler.connection.settimeout(self.client_timeout_s)
        try:
            self._forward(handler, url, b"".join(parts), key)
        except (OSError, ValueError, http.client.HTTPException):
            self._send(handler, 502, b'{"error": "upstream unavailable"}', close=True)

    def _authorized(self, handler: BaseHTTPRequestHandler) -> bool:
        header = handler.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            self._send(handler, 401, b'{"error": "missing token"}', close=True)
            return False
        supplied = header[len("Bearer ") :]
        if not supplied.isascii():
            self._send(handler, 401, b'{"error": "invalid token"}', close=True)
            return False
        with self._lock:
            tokens = tuple(self._tokens)
        for token in tokens:
            if hmac.compare_digest(token, supplied):
                return True
        self._send(handler, 401, b'{"error": "invalid token"}', close=True)
        return False

    def _method_not_allowed(self, handler: BaseHTTPRequestHandler) -> None:
        self._send(handler, 405, b'{"error": "method not allowed"}', close=True)

    def _forward(
        self, handler: BaseHTTPRequestHandler, url: str, body: bytes, key: str | None
    ) -> None:
        headers = {"Content-Type": "application/json"}
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                status = response.status
                content_type = response.headers.get("Content-Type", "application/json")
                if self._is_event_stream(content_type):
                    self._stream(handler, response, status, content_type)
                    return
                data = response.read(MAX_BODY_BYTES + 1)
        except urllib.error.HTTPError as exc:
            status = exc.code
            content_type = (
                exc.headers.get("Content-Type", "application/json")
                if exc.headers
                else "application/json"
            )
            data = exc.read(MAX_BODY_BYTES + 1)
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            self._send(handler, 502, b'{"error": "upstream unavailable"}', close=True)
            return
        if len(data) > MAX_BODY_BYTES:
            self._send(
                handler, 502, b'{"error": "upstream response too large"}', close=True
            )
            return
        self._send(handler, status, data, content_type=content_type)

    @staticmethod
    def _is_event_stream(content_type: str) -> bool:
        return content_type.split(";", 1)[0].strip().lower() == "text/event-stream"

    @staticmethod
    def _stream(
        handler: BaseHTTPRequestHandler,
        response: http.client.HTTPResponse,
        status: int,
        content_type: str,
    ) -> None:
        stop = threading.Event()
        upstream_sock = None
        try:
            upstream_sock = socket.socket(fileno=os.dup(response.fileno()))
        except (AttributeError, OSError, ValueError):
            upstream_sock = None

        def watch_client() -> None:
            connection = handler.connection
            disconnected = False
            while not stop.is_set():
                try:
                    readable, _, _ = select.select([connection], [], [], 0.1)
                except (OSError, ValueError):
                    disconnected = True
                    break
                if not readable:
                    continue
                try:
                    peek = connection.recv(1, socket.MSG_PEEK)
                except (BlockingIOError, InterruptedError):
                    continue
                except OSError:
                    disconnected = True
                    break
                if peek != b"":
                    stop.wait(0.05)
                    continue
                disconnected = True
                break
            if disconnected:
                handler.close_connection = True
                if upstream_sock is not None:
                    try:
                        upstream_sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

        watcher = (
            threading.Thread(target=watch_client, daemon=True)
            if upstream_sock is not None
            else None
        )
        if watcher is not None:
            watcher.start()
        try:
            handler.send_response(status)
            handler.send_header("Content-Type", content_type)
            handler.send_header("Transfer-Encoding", "chunked")
            handler.send_header("Connection", "close")
            handler.close_connection = True
            handler.end_headers()
            handler.wfile.flush()
            total = 0
            while True:
                chunk = response.read1(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_BODY_BYTES:
                    return
                handler.wfile.write(
                    f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n"
                )
                handler.wfile.flush()
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
        except (OSError, ValueError, http.client.HTTPException):
            handler.close_connection = True
        finally:
            stop.set()
            if upstream_sock is not None:
                try:
                    upstream_sock.close()
                except OSError:
                    pass
            if watcher is not None:
                watcher.join(timeout=0.3)

    @staticmethod
    def _send(
        handler: BaseHTTPRequestHandler,
        status: int,
        body: bytes,
        content_type: str = "application/json",
        close: bool = False,
    ) -> None:
        try:
            handler.send_response(status)
            handler.send_header("Content-Type", content_type)
            handler.send_header("Content-Length", str(len(body)))
            if close:
                handler.send_header("Connection", "close")
                handler.close_connection = True
            handler.end_headers()
            if handler.command != "HEAD":
                handler.wfile.write(body)
        except OSError:
            handler.close_connection = True
