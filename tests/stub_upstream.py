"""Scripted policy and reranker stubs for the proxy tests and the live smoke.

Stdlib only. Both servers bind ``127.0.0.1`` and never log a header.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _send(handler: BaseHTTPRequestHandler, payload: dict, status: int = 200) -> None:
    data = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _read_body(handler: BaseHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length") or 0)
    raw = handler.rfile.read(length) if length > 0 else b""
    try:
        body = json.loads(raw or b"{}")
    except json.JSONDecodeError:
        return {}
    return body if isinstance(body, dict) else {}


def _last_user(body: dict) -> str:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
    return ""


def _chat_completion(call: dict) -> dict:
    return {
        "id": "chatcmpl-stub",
        "object": "chat.completion",
        "created": 0,
        "model": "stub-policy",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{call['name']}",
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call["arguments"]),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


class StubPolicyHandler(BaseHTTPRequestHandler):
    """First chat call searches, later calls answer. ``/tokenize`` counts."""

    calls: list[dict] = []
    chat_count = 0
    fail_status = 0
    redirect_to: str | None = None

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        body = _read_body(self)
        StubPolicyHandler.calls.append(
            {"path": self.path, "headers": dict(self.headers), "body": body}
        )
        if StubPolicyHandler.redirect_to:
            self.send_response(StubPolicyHandler.fail_status or 302)
            self.send_header("Location", StubPolicyHandler.redirect_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if StubPolicyHandler.fail_status:
            _send(self, {"error": "stub failure"}, StubPolicyHandler.fail_status)
            return
        if self.path == "/tokenize":
            _send(self, {"count": 1000})
            return
        if self.path == "/v1/chat/completions":
            StubPolicyHandler.chat_count += 1
            if StubPolicyHandler.chat_count == 1:
                call = {"name": "search_docs", "arguments": {"query": _last_user(body)}}
            else:
                call = {"name": "answer", "arguments": {"value": "stub answer"}}
            _send(self, _chat_completion(call))
            return
        _send(self, {"error": "not found"}, 404)

    def log_message(self, *args) -> None:
        pass


class StubRerankHandler(BaseHTTPRequestHandler):
    """One score per document, highest first."""

    calls: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        body = _read_body(self)
        StubRerankHandler.calls.append(
            {"path": self.path, "headers": dict(self.headers), "body": body}
        )
        if self.path != "/score":
            _send(self, {"error": "not found"}, 404)
            return
        documents = body.get("documents")
        if not isinstance(documents, list):
            documents = []
        rows = [
            {"index": index, "score": float(len(documents) - index)}
            for index in range(len(documents))
        ]
        _send(self, {"data": rows})

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-port", type=int, default=18000)
    parser.add_argument("--rerank-port", type=int, default=18001)
    args = parser.parse_args()
    servers = [
        ThreadingHTTPServer(("127.0.0.1", args.policy_port), StubPolicyHandler),
        ThreadingHTTPServer(("127.0.0.1", args.rerank_port), StubRerankHandler),
    ]
    threads = [
        threading.Thread(target=server.serve_forever, daemon=True) for server in servers
    ]
    for thread in threads:
        thread.start()
    policy, rerank = servers
    print(
        "policy http://127.0.0.1:"
        f"{policy.server_address[1]}/v1 rerank http://127.0.0.1:"
        f"{rerank.server_address[1]}/score",
        flush=True,
    )
    try:
        for thread in threads:
            thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
