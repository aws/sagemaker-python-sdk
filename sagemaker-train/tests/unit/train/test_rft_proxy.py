"""Tests for the RFT inference proxy returned by get_inference_proxy()."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
import requests

from sagemaker.train.rft import (
    RolloutFeedbackClient,
    clear_rollout_context,
    get_inference_proxy,
    sagemaker_rft_handler,
    set_rollout_context,
)
from sagemaker.train.rft import feedback as feedback_module
from sagemaker.train.rft import proxy as proxy_module

METADATA = {"jobArn": "test-job", "rolloutId": "test-rollout"}
REDIRECT_TARGET = "https://attacker.example.com/steal"
SSE_CHUNKS = [b'data: {"delta": "Hel"}\n\n', b'data: {"delta": "lo"}\n\n', b"data: [DONE]\n\n"]


class _Upstream(BaseHTTPRequestHandler):
    """Stands in for the RFT Runtime Service and records what it receives."""

    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received.append({"path": self.path, "headers": self.headers, "body": body})
        if self.server.redirect:
            self.send_response(self.server.redirect)
            self.send_header("Location", REDIRECT_TARGET)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.headers["Authorization"] in self.server.rejected:
            response = b'{"error": {"code": "access_denied"}}'
            self.send_response(403)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)
            return
        self.send_response(200)
        if body.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for chunk in SSE_CHUNKS:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            self.wfile.write(b"0\r\n\r\n")
        else:
            response = json.dumps({"id": "completion"}).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    def log_message(self, *args):
        pass


@pytest.fixture
def upstream(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    server.received = []
    server.rejected = set()
    server.redirect = None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # Point the proxy at the loopback stand-in directly.
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(proxy_module, "_runtime_endpoint", lambda metadata, region: url)
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def tokens(monkeypatch):
    issued = []

    def generate_token(region=None):
        issued.append(f"token-{len(issued) + 1}")
        return issued[-1]

    monkeypatch.setattr(proxy_module, "generate_token", generate_token)
    return issued


@pytest.fixture
def feedback(monkeypatch):
    reports = {}
    monkeypatch.setattr(
        RolloutFeedbackClient, "_bearer_post", lambda self, path, body: reports.update({path: body})
    )
    return reports


def _complete(proxy, **body):
    return requests.post(
        f"{proxy.base_url}/chat/completions",
        json={"model": proxy.model_id, "messages": [], **body},
        headers={"Authorization": f"Bearer {proxy.api_key}"},
        stream=body.get("stream", False),
    )


@pytest.fixture(autouse=True)
def _clear_context():
    yield
    clear_rollout_context()


def test_rollout_inference_through_proxy(upstream, tokens, feedback):
    seen = {}

    @sagemaker_rft_handler
    def handler(payload):
        proxy = get_inference_proxy()
        assert get_inference_proxy() is proxy
        seen["proxy"] = proxy
        seen["response"] = _complete(proxy, temperature=1.0, max_completion_tokens=8).json()
        return {"reward": 1.0}

    inference_params = {"temperature": 0.2, "topP": 0.9, "maxTokens": 64}
    handler({"metadata": METADATA, "inferenceParams": inference_params})

    assert seen["response"] == {"id": "completion"}
    (received,) = upstream.received
    assert received["path"] == "/v1/chat/completions"
    assert received["headers"]["Authorization"] == "Bearer token-1"
    assert received["headers"]["X-Amzn-SageMaker-Job-Arn"] == "test-job"
    assert received["headers"]["X-Amzn-SageMaker-Trajectory-Id"] == "test-rollout"
    # The rollout's sampling parameters override the agent's.
    assert received["body"] == {
        "model": "default",
        "messages": [],
        "temperature": 0.2,
        "top_p": 0.9,
        "max_completion_tokens": 64,
    }
    assert "/update-reward" in feedback
    # The proxy is closed with the rollout.
    with pytest.raises(requests.ConnectionError):
        _complete(seen["proxy"])
    with pytest.raises(RuntimeError):
        get_inference_proxy()


def test_streams_response_through(upstream, tokens):
    set_rollout_context(METADATA)
    response = _complete(get_inference_proxy(), stream=True)

    assert response.headers["Content-Type"] == "text/event-stream"
    assert b"".join(response.iter_content(chunk_size=None)) == b"".join(SSE_CHUNKS)


def test_rejects_requests_without_the_proxy_key(upstream, tokens):
    set_rollout_context(METADATA)
    proxy = get_inference_proxy()
    response = requests.post(
        f"{proxy.base_url}/chat/completions", json={}, headers={"Authorization": "Bearer token-1"}
    )

    assert response.status_code == 401
    assert upstream.received == []


def test_requires_a_rollout_context():
    with pytest.raises(RuntimeError, match="during a rollout"):
        get_inference_proxy()


def test_regenerates_token_after_5_minutes(upstream, tokens, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(proxy_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    set_rollout_context(METADATA)
    proxy = get_inference_proxy()

    _complete(proxy)
    now[0] = 4 * 60
    _complete(proxy)
    now[0] = 6 * 60
    _complete(proxy)

    sent = [received["headers"]["Authorization"] for received in upstream.received]
    assert sent == ["Bearer token-1", "Bearer token-1", "Bearer token-2"]


def test_retries_once_with_a_new_token_after_an_auth_failure(upstream, tokens):
    set_rollout_context(METADATA)
    proxy = get_inference_proxy()

    upstream.rejected = {"Bearer token-1"}
    assert _complete(proxy).status_code == 200
    # A second rejection is passed through instead of retried again.
    upstream.rejected = {"Bearer token-2", "Bearer token-3"}
    assert _complete(proxy).status_code == 403

    sent = [received["headers"]["Authorization"] for received in upstream.received]
    assert sent == ["Bearer token-1", "Bearer token-2", "Bearer token-2", "Bearer token-3"]


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_upstream_redirect_is_not_relayed(upstream, tokens, caplog, status):
    set_rollout_context(METADATA)
    proxy = get_inference_proxy()
    upstream.redirect = status

    response = requests.post(
        f"{proxy.base_url}/chat/completions",
        json={"model": proxy.model_id, "messages": []},
        headers={"Authorization": f"Bearer {proxy.api_key}"},
        allow_redirects=False,
    )

    assert response.status_code == 502
    assert "Location" not in response.headers
    assert REDIRECT_TARGET not in response.text
    assert str(upstream.server_port) not in response.text
    assert len(upstream.received) == 1
    assert all(REDIRECT_TARGET not in record.getMessage() for record in caplog.records)


def test_proxy_uses_the_validated_runtime_endpoint():
    # The same resolution, metadata.endpoint validation included, as the feedback client.
    assert proxy_module._runtime_endpoint is feedback_module._runtime_endpoint
    assert proxy_module._runtime_region is feedback_module._runtime_region
