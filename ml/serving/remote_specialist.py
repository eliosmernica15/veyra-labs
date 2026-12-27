#!/usr/bin/env python3
"""Remote third-party specialist backend (OpenAI-compatible HTTP).

This is the *only* sanctioned way to reach a large teacher/specialist such
as DeepSeek-V4.1-Flash-1214 from Soren: through a paid, owner-configured
remote endpoint (for example a Hugging Face Inference Providers route or a
self-hosted vLLM server) speaking the OpenAI-compatible chat-completions
protocol. The 510 GB weights are never downloaded, never loaded locally and
never merged into Soren; see ``docs/soren/SOREN_LARGE_MODELS.md``.

Configuration comes exclusively from the environment (or explicit
constructor arguments, which exist for tests):

- ``SOREN_SPECIALIST_BASE_URL`` - base URL of the endpoint, e.g. a hosted
  provider's ``/v1`` base or a loopback ``http://localhost:8000/v1`` server.
  This repository ships no default: without this variable nothing is called.
- ``SOREN_SPECIALIST_API_KEY`` - bearer key for paid endpoints. Optional for
  key-less local servers; when set it is sent only as an Authorization
  header and is never logged, included in metadata, or echoed in errors.
- ``SOREN_SPECIALIST_MODEL`` - model identifier string the endpoint expects.
- ``SOREN_SPECIALIST_REVISION`` - optional pinned upstream revision, carried
  through provenance only (unused for routing).

No provider URL is hardcoded anywhere in this module: with no endpoint
configured, :meth:`RemoteSpecialistBackend.load` refuses cleanly and no
network call is ever attempted. Provenance is never blurred:
``origin="third_party_foundation"`` and ``is_local=False`` always, with the
upstream source model id / revision passed through verbatim.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from ml.serving.backends import (
    BackendHealth,
    BackendNotLoadedError,
    ContextLengthExceededError,
    GenerationChunk,
    GenerationResult,
    InvalidGenerationRequestError,
    ModelMetadata,
    ModelServiceError,
)
from ml.serving.hf_foundation import THIRD_PARTY_FOUNDATION, FoundationProvenance

logger = logging.getLogger(__name__)

ENV_BASE_URL = "SOREN_SPECIALIST_BASE_URL"
ENV_API_KEY = "SOREN_SPECIALIST_API_KEY"
ENV_MODEL = "SOREN_SPECIALIST_MODEL"
ENV_REVISION = "SOREN_SPECIALIST_REVISION"

_MAX_PROMPT_CHARS = 32_000
_MAX_RESPONSE_BYTES = 1_000_000
_MAX_OUTPUT_TOKENS = 2_048

# A transport posts one chat-completions request and returns
# (http_status, body_bytes). Tests inject fakes; production uses requests,
# mirroring services/api/backends.py.
HttpTransport = Callable[[str, Dict[str, str], Dict[str, Any], float], Tuple[int, bytes]]


class RemoteSpecialistUnavailable(ModelServiceError):
    """The remote specialist endpoint is not (safely) configured or reachable."""


class RemoteSpecialistError(ModelServiceError):
    """The configured remote specialist returned an unusable response."""


@dataclass(frozen=True)
class RemoteSpecialistConfig:
    """Resolved endpoint configuration. ``api_key`` must never be repr'd/logged."""

    base_url: str
    model: str
    api_key: Optional[str] = None
    revision: str = ""
    timeout: float = 60.0

    @property
    def endpoint_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    @property
    def hostname(self) -> str:
        return urlsplit(self.base_url).hostname or ""


def _is_loopback(hostname: str) -> bool:
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _requests_transport(url: str, headers: Dict[str, str],
                        payload: Dict[str, Any], timeout: float) -> Tuple[int, bytes]:
    """Production transport over ``requests`` (already used in this repo)."""
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - requests ships with the repo env
        raise RemoteSpecialistUnavailable(
            "requests is not installed; remote specialist transport unavailable"
        ) from exc
    try:
        response = requests.post(
            url, headers=headers, json=payload,
            timeout=(3, timeout), stream=True, allow_redirects=False,
        )
    except requests.RequestException as exc:
        # Never propagate transport exception text: it may embed the URL/headers.
        raise RemoteSpecialistUnavailable(
            "remote specialist endpoint could not be reached"
        ) from exc
    try:
        if not 200 <= response.status_code < 300:
            return int(response.status_code), b""
        body = bytearray()
        for chunk in response.iter_content(chunk_size=64 * 1024):
            body.extend(chunk)
            if len(body) > _MAX_RESPONSE_BYTES:
                raise RemoteSpecialistError(
                    "remote specialist response exceeded the size limit"
                )
        return int(response.status_code), bytes(body)
    finally:
        response.close()


def _validate_base_url(base_url: str) -> Optional[str]:
    """Return a problem string, or ``None`` when the URL is safe to use."""
    parsed = urlsplit(base_url.rstrip("/"))
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        return "SOREN_SPECIALIST_BASE_URL must be an absolute HTTP(S) URL without credentials, query or fragment"
    if parsed.scheme != "https" and not _is_loopback(parsed.hostname):
        return "remote (non-loopback) specialist endpoints must use HTTPS"
    return None


class RemoteSpecialistBackend:
    """Serving-protocol backend over an OpenAI-compatible remote endpoint."""

    origin = THIRD_PARTY_FOUNDATION

    def __init__(
        self,
        source_model_id: Optional[str] = None,
        *,
        revision: Optional[str] = None,
        context_length: int = 0,
        parameter_count: int = 0,
        license_claimed: str = "",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0,
        transport: Optional[HttpTransport] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> None:
        env = os.environ if environ is None else environ
        resolved_base = base_url if base_url is not None else env.get(ENV_BASE_URL, "")
        resolved_model = model if model is not None else env.get(ENV_MODEL, "")
        resolved_key = api_key if api_key is not None else env.get(ENV_API_KEY) or None
        resolved_revision = (
            revision if revision is not None else env.get(ENV_REVISION, "")
        ) or ""
        if isinstance(timeout, bool) or not 1 <= float(timeout) <= 120:
            raise ValueError("timeout must be between 1 and 120 seconds")

        self._source_model_id = (
            source_model_id or resolved_model or "remote-specialist"
        )
        self._revision = resolved_revision
        self._transport: HttpTransport = transport or _requests_transport
        self._loaded = False

        self._config: Optional[RemoteSpecialistConfig] = None
        self._config_problems: list[str] = []
        missing = []
        if not resolved_base:
            missing.append(ENV_BASE_URL)
        if not resolved_model:
            missing.append(ENV_MODEL)
        if missing:
            self._config_problems = [
                f"{name} is not configured" for name in missing
            ]
        else:
            problem = _validate_base_url(resolved_base)
            if problem:
                self._config_problems = [problem]
            else:
                self._config = RemoteSpecialistConfig(
                    base_url=resolved_base.rstrip("/"),
                    model=resolved_model,
                    api_key=resolved_key or None,
                    revision=resolved_revision,
                    timeout=float(timeout),
                )

        hostname = self._config.hostname if self._config else ""
        # Metadata deliberately carries no endpoint URL and never the API key.
        self._metadata = ModelMetadata(
            model_id=self._source_model_id,
            display_name=self._source_model_id,
            source=self._source_model_id if hostname == "" else f"remote:{hostname}",
            revision=self._revision,
            context_length=int(context_length),
            parameter_count=int(parameter_count),
            license=license_claimed,
            is_local=False,
            architecture="remote-openai-compatible",
        )

    def __repr__(self) -> str:  # never include endpoint URL or key
        return (
            f"RemoteSpecialistBackend(model_id={self._metadata.model_id!r}, "
            f"loaded={self._loaded})"
        )

    # -- identity / provenance ---------------------------------------------

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def is_local(self) -> bool:
        return False

    @property
    def is_remote(self) -> bool:
        return True

    @property
    def source_model_id(self) -> str:
        return self._source_model_id

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def configured(self) -> bool:
        return self._config is not None

    @property
    def provenance(self) -> FoundationProvenance:
        return FoundationProvenance(
            source_model_id=self._source_model_id,
            revision=self._revision,
            artifact_hashes={},
            origin=THIRD_PARTY_FOUNDATION,
            is_local=False,
        )

    def _config_error_text(self) -> str:
        names = ", ".join(self._config_problems)
        return (
            "remote specialist endpoint is not configured: "
            f"{names}. Set SOREN_SPECIALIST_BASE_URL and SOREN_SPECIALIST_MODEL "
            "(and SOREN_SPECIALIST_API_KEY for paid endpoints) to route to a "
            "third-party specialist; no endpoint is contacted otherwise."
        )

    # -- lifecycle -----------------------------------------------------------

    def load(self) -> ModelMetadata:
        """Validate configuration only; performs no network call.

        Endpoint reachability is established by the first generation request,
        so loading a not-yet-configured stub can never place a paid call.
        """
        if self._config is None:
            raise RemoteSpecialistUnavailable(self._config_error_text())
        self._loaded = True
        logger.info("remote specialist backend configured for model %r", self._source_model_id)
        return self._metadata

    def unload(self) -> None:
        self._loaded = False

    def ready(self) -> bool:
        return self._loaded

    def health(self) -> BackendHealth:
        if self._config is None:
            return BackendHealth(
                status="error",
                model_id=self._metadata.model_id,
                loaded=False,
                ready=False,
                detail="remote specialist not configured (endpoint env vars missing)",
            )
        return BackendHealth(
            status="ok" if self._loaded else "not_loaded",
            model_id=self._metadata.model_id,
            loaded=self._loaded,
            ready=self._loaded,
            detail="third-party foundation backend (remote OpenAI-compatible endpoint)",
        )

    # -- generation ------------------------------------------------------------

    def _require_loaded(self) -> None:
        if self._config is None:
            raise RemoteSpecialistUnavailable(self._config_error_text())
        if not self._loaded:
            raise BackendNotLoadedError(
                f"Backend for {self._metadata.model_id!r} is not loaded"
            )

    def count_tokens(self, text: str) -> int:
        """Whitespace word-count approximation (no local tokenizer exists).

        Protocol-compatible only; the endpoint's own usage counts in the
        generation response are authoritative when present.
        """
        self._require_loaded()
        return len(text.split())

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: Optional[int] = None,
        stop: Sequence[str] = (),
    ) -> GenerationResult:
        """POST one chat-completions request to the configured endpoint.

        ``top_k`` is accepted for protocol compatibility but not forwarded:
        sampling parameters beyond the OpenAI-compatible core are
        endpoint-defined and forwarding unknown fields can make paid
        providers reject the request outright.
        """
        self._require_loaded()
        assert self._config is not None
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > _MAX_PROMPT_CHARS:
            raise InvalidGenerationRequestError(
                f"prompt must contain 1-{_MAX_PROMPT_CHARS} characters"
            )
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise InvalidGenerationRequestError("max_tokens must be at least 1")
        if max_tokens > _MAX_OUTPUT_TOKENS:
            raise InvalidGenerationRequestError(
                f"max_tokens must be at most {_MAX_OUTPUT_TOKENS} for remote specialists"
            )
        if isinstance(temperature, bool) or not 0 <= float(temperature) <= 2:
            raise InvalidGenerationRequestError("temperature must be between 0 and 2")
        if isinstance(top_p, bool) or not 0 < float(top_p) <= 1:
            raise InvalidGenerationRequestError("top_p must be in (0, 1]")
        prompt_tokens_known = self._metadata.context_length
        if prompt_tokens_known > 0 and self.count_tokens(prompt) + max_tokens > prompt_tokens_known:
            raise ContextLengthExceededError(
                "prompt plus requested generation exceeds the model's context length"
            )

        headers = {"Content-Type": "application/json"}
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"
        payload: Dict[str, Any] = {
            "model": self._config.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stream": False,
        }
        if stop:
            payload["stop"] = list(stop)

        try:
            status, body = self._transport(
                self._config.endpoint_url, headers, payload, self._config.timeout
            )
        except (RemoteSpecialistUnavailable, RemoteSpecialistError):
            raise
        except Exception as exc:  # transport errors may embed URL/headers/key
            logger.warning(
                "remote specialist transport failed for model %r",
                self._source_model_id,
            )
            raise RemoteSpecialistUnavailable(
                "remote specialist endpoint could not be reached"
            ) from exc

        if not 200 <= int(status) < 300:
            logger.warning(
                "remote specialist endpoint for model %r returned HTTP %s",
                self._source_model_id, int(status),
            )
            raise RemoteSpecialistError(
                f"remote specialist endpoint returned HTTP {int(status)}"
            )

        try:
            result = json.loads(body)
            choice = result["choices"][0]
            text = choice["message"]["content"]
            finish_raw = str(choice.get("finish_reason") or "stop")
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, IndexError, TypeError) as exc:
            raise RemoteSpecialistError(
                "remote specialist returned an invalid completion response"
            ) from exc
        if not isinstance(text, str):
            raise RemoteSpecialistError(
                "remote specialist returned non-text completion content"
            )

        usage = result.get("usage") if isinstance(result, dict) else None
        if isinstance(usage, dict):
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
        else:
            prompt_tokens = len(prompt.split())
            completion_tokens = len(text.split())

        return GenerationResult(
            text=text,
            finish_reason=finish_raw if finish_raw in ("stop", "length") else "stop",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def generate_stream(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: Optional[int] = None,
        stop: Sequence[str] = (),
    ) -> Iterator[GenerationChunk]:
        """Non-incremental stream: the remote call is atomic (see hf_foundation)."""
        result = self.generate(
            prompt, max_tokens=max_tokens, temperature=temperature,
            top_p=top_p, top_k=top_k, stop=stop,
        )
        yield GenerationChunk(text=result.text, token_count=result.completion_tokens)
        yield GenerationChunk(text="", finish_reason=result.finish_reason, token_count=0)


__all__ = [
    "ENV_API_KEY",
    "ENV_BASE_URL",
    "ENV_MODEL",
    "ENV_REVISION",
    "HttpTransport",
    "RemoteSpecialistBackend",
    "RemoteSpecialistConfig",
    "RemoteSpecialistError",
    "RemoteSpecialistUnavailable",
]
