"""Local inference proxy for RFT rollouts.

``get_inference_proxy()`` gives a rollout a loopback, OpenAI-compatible endpoint. The
proxy forwards ``/v1/*`` to the RFT Runtime Service with the SageMaker bearer token, the
trajectory headers and the rollout's sampling parameters, and streams responses back.
"""

from __future__ import annotations

import hmac
import json
import logging
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import requests

from sagemaker.core.token_generator import generate_token
from sagemaker.train.rft.context import _inference_proxy, get_inference_params, get_rollout_context
from sagemaker.train.rft.feedback import _runtime_endpoint, _runtime_region
from sagemaker.train.rft.headers import make_inference_headers
from sagemaker.train.rft.models import RolloutMetadata

logger = logging.getLogger(__name__)

# The RFT Runtime Service rejects a token about 15 minutes after it is signed, so regenerating
# every 5 minutes keeps the token in use well inside that.
_TOKEN_REFRESH_SECONDS = 300

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
_DROPPED_REQUEST_HEADERS = _HOP_BY_HOP_HEADERS | {"host", "authorization", "content-length"}
_DROPPED_RESPONSE_HEADERS = _HOP_BY_HOP_HEADERS | {"content-length"}

_OUTSIDE_ROLLOUT = (
    "get_inference_proxy() must be called during a rollout: inside a @sagemaker_rft_handler "
    "entrypoint, or between set_rollout_context() and clear_rollout_context()."
)


def get_inference_proxy() -> _InferenceProxy:
    """Return the current rollout's inference proxy, starting it on the first call.

    The proxy listens on ``127.0.0.1`` and forwards OpenAI-compatible requests to the RFT
    Runtime Service, adding the SageMaker bearer token (regenerated every 5 minutes), the
    trajectory headers and the rollout's ``inferenceParams``. Point any OpenAI-compatible
    client at it with the returned object's attributes:

    * ``base_url``: the proxy's ``/v1`` URL.
    * ``api_key``: a random key the proxy requires as the bearer token.
    * ``model_id``: the model name to send, ``"default"``.

    Later calls in the same rollout return the same proxy. It is closed when the rollout
    context is cleared, which ``sagemaker_rft_handler`` does when the handler returns.

    Example::

        from sagemaker.train.rft import get_inference_proxy, sagemaker_rft_handler
        from strands import Agent
        from strands.models.openai import OpenAIModel

        @sagemaker_rft_handler
        def handle_rollout(payload):
            proxy = get_inference_proxy()
            model = OpenAIModel(
                model_id=proxy.model_id,
                client_args={"api_key": proxy.api_key, "base_url": proxy.base_url},
            )
            agent = Agent(model=model, tools=[...])
            result = agent(payload["prompt"])
            return {"reward": compute_reward(result)}

    Raises:
        RuntimeError: If called outside a rollout, or no token can be generated.
        ValueError: If the region or ``RFT_STAGE`` is invalid.
    """
    metadata = get_rollout_context()
    if metadata is None:
        raise RuntimeError(_OUTSIDE_ROLLOUT)
    proxy = _inference_proxy.get()
    if proxy is None:
        proxy = _InferenceProxy(metadata, get_inference_params())
        _inference_proxy.set(proxy)
    return proxy


class _InferenceProxy:
    """A loopback server forwarding one rollout's inference requests."""

    def __init__(
        self,
        metadata: dict[str, Any] | RolloutMetadata,
        inference_params: dict[str, Any] | None,
    ) -> None:
        if isinstance(metadata, RolloutMetadata):
            metadata = metadata.model_dump()
        self._region = _runtime_region(metadata)
        self._endpoint = _runtime_endpoint(metadata, self._region)
        self._headers = make_inference_headers(metadata)
        self._sampling = _sampling_params(inference_params)
        self._token_lock = threading.Lock()
        self._token = generate_token(region=self._region)
        self._token_time = time.monotonic()

        self.model_id = "default"
        self.api_key = secrets.token_urlsafe(32)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_class(self))
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self._server.server_port}/v1"

    def close(self) -> None:
        """Stop accepting requests."""
        self._server.shutdown()
        self._server.server_close()

    def _bearer(self, force_refresh: bool = False) -> str:
        with self._token_lock:
            if force_refresh or time.monotonic() - self._token_time > _TOKEN_REFRESH_SECONDS:
                self._token = generate_token(region=self._region)
                self._token_time = time.monotonic()
            return f"Bearer {self._token}"

    def _with_sampling(self, path: str, body: bytes) -> bytes:
        """Set the rollout's sampling parameters on a completions request."""
        if not self._sampling or not path.partition("?")[0].endswith("completions"):
            return body
        try:
            request = json.loads(body)
        except ValueError:
            return body
        if not isinstance(request, dict):
            return body
        for name, value in self._sampling.items():
            if name == "max_tokens" and "max_completion_tokens" in request:
                name = "max_completion_tokens"
            request[name] = value
        return json.dumps(request).encode()


_SAMPLING_FIELDS = (("temperature", "temperature"), ("max_tokens", "maxTokens"), ("top_p", "topP"))


def _sampling_params(inference_params: dict[str, Any] | None) -> dict[str, Any]:
    """Map inference params, in snake_case or camelCase, to OpenAI request fields."""
    params = inference_params or {}
    sampling = {}
    for snake, camel in _SAMPLING_FIELDS:
        value = params.get(snake) if params.get(snake) is not None else params.get(camel)
        if value is not None:
            sampling[snake] = value
    return sampling


def _handler_class(proxy: _InferenceProxy) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        """Forwards ``/v1/*`` requests carrying the proxy's key to the runtime service."""

        def log_message(self, *args: Any) -> None:
            logger.debug(*args)

        def _forward(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if not self.path.startswith("/v1/"):
                return self._error(404, "Not found")
            authorization = self.headers.get("Authorization", "").encode()
            if not hmac.compare_digest(authorization, f"Bearer {proxy.api_key}".encode()):
                return self._error(401, "Invalid API key for the inference proxy")
            if self.command == "POST":
                body = proxy._with_sampling(self.path, body)
            headers = {
                name: value
                for name, value in self.headers.items()
                if name.lower() not in _DROPPED_REQUEST_HEADERS
            }
            headers.update(proxy._headers)

            def send(force_refresh: bool = False) -> requests.Response:
                headers["Authorization"] = proxy._bearer(force_refresh)
                return requests.request(
                    self.command,
                    proxy._endpoint + self.path,
                    data=body,
                    headers=headers,
                    stream=True,
                    timeout=(30, None),
                    allow_redirects=False,
                )

            try:
                upstream = send()
                if upstream.status_code in (401, 403):
                    # Rejected: send once more with a newly signed token.
                    upstream.close()
                    upstream = send(force_refresh=True)
            except requests.RequestException as e:
                return self._error(502, f"RFT Runtime Service unreachable: {e}")
            if 300 <= upstream.status_code < 400:
                # Never relay a redirect: the client would follow its Location off the service.
                logger.warning(
                    "Inference proxy: redirect not relayed: status=%s", upstream.status_code
                )
                upstream.close()
                return self._error(502, "RFT Runtime Service returned a redirect")
            with upstream:
                self.send_response(upstream.status_code)
                for name, value in upstream.headers.items():
                    if name.lower() not in _DROPPED_RESPONSE_HEADERS:
                        self.send_header(name, value)
                self.end_headers()
                # Undecoded, so Content-Encoding passes through for the client to decode.
                # A failure mid-stream propagates, and the server drops the connection.
                for chunk in upstream.raw.stream(64 * 1024, decode_content=False):
                    if chunk:
                        self.wfile.write(chunk)

        do_GET = do_POST = _forward

        def _error(self, status: int, message: str) -> None:
            body = json.dumps({"error": {"message": message, "code": status}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return _Handler
