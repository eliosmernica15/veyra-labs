from __future__ import annotations

import ipaddress
import json
import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

import requests

_MAX_PROMPT_CHARS = 32_000
_MAX_RESPONSE_BYTES = 1_000_000
_MAX_OUTPUT_TOKENS = 2_048
_BACKEND_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class BackendError(RuntimeError):
    """A configured inference backend failed to return a valid response."""


@dataclass(frozen=True)
class BackendIdentity:
    backend_id: str
    provider: str
    model: str
    is_local: bool
    privacy_disclosure: str


class OpenAICompatibleBackend:
    """Configured OpenAI-compatible chat-completions backend."""

    def __init__(
        self,
        *,
        backend_id: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
    ) -> None:
        if not _BACKEND_ID.fullmatch(backend_id):
            raise ValueError("Backend ID must be 1-64 letters, digits, dots, underscores, or hyphens")
        if not model or len(model) > 128:
            raise ValueError("Backend model must contain 1-128 characters")

        parsed = urlsplit(base_url.rstrip("/"))
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Backend URL must be an absolute HTTP(S) URL without credentials")
        is_local = self._is_loopback(parsed.hostname)
        if parsed.scheme != "https" and not is_local:
            raise ValueError("Remote inference backends must use HTTPS")

        self.identity = BackendIdentity(
            backend_id=backend_id,
            provider="openai-compatible",
            model=model,
            is_local=is_local,
            privacy_disclosure=(
                "Prompt stays on the configured loopback service."
                if is_local
                else f"Prompt is sent to the configured remote backend at {parsed.hostname}."
            ),
        )
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        timeout: float = 60,
    ) -> dict[str, str | bool]:
        if not prompt.strip() or len(prompt) > _MAX_PROMPT_CHARS:
            raise ValueError(f"Prompt must contain 1-{_MAX_PROMPT_CHARS} characters")
        if not 1 <= max_tokens <= _MAX_OUTPUT_TOKENS:
            raise ValueError(f"max_tokens must be between 1 and {_MAX_OUTPUT_TOKENS}")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if not 1 <= timeout <= 120:
            raise ValueError("timeout must be between 1 and 120 seconds")

        endpoint = (
            f"{self._base_url}/chat/completions"
            if self._base_url.endswith("/v1")
            else f"{self._base_url}/v1/chat/completions"
        )
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {
            "model": self.identity.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }

        try:
            response = requests.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=(3, timeout),
                stream=True,
                allow_redirects=False,
            )
            if not 200 <= response.status_code < 300:
                raise BackendError(
                    f"Inference backend returned HTTP {response.status_code}"
                )
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_content(chunk_size=64 * 1024):
                body.extend(chunk)
                if len(body) > _MAX_RESPONSE_BYTES:
                    raise BackendError("Inference backend response exceeded the size limit")
        except BackendError:
            raise
        except requests.RequestException as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status is not None:
                raise BackendError(f"Inference backend returned HTTP {status}") from None
            raise BackendError("Inference backend could not be reached") from None
        finally:
            if "response" in locals():
                response.close()

        try:
            result = json.loads(body)
            output = result["choices"][0]["message"]["content"]
        except (
            json.JSONDecodeError,
            UnicodeDecodeError,
            KeyError,
            IndexError,
            TypeError,
        ) as exc:
            raise BackendError("Inference backend returned an invalid completion response") from exc
        if not isinstance(output, str):
            raise BackendError("Inference backend returned non-text completion content")

        return {
            "backend_id": self.identity.backend_id,
            "provider": self.identity.provider,
            "model": self.identity.model,
            "is_local": self.identity.is_local,
            "privacy_disclosure": self.identity.privacy_disclosure,
            "output": output,
        }

    @staticmethod
    def _is_loopback(hostname: str) -> bool:
        if hostname.lower() == "localhost":
            return True
        try:
            return ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            return False


_OLLAMA_LOOPBACK = "http://127.0.0.1:11434"
# Prefer Mac-friendly quantized instruct models (≈3–8B Q4 fits typical Apple Silicon).
_OLLAMA_MODEL_PREFERENCE = (
    "veyra",
    "veyra:latest",
    "qwen2.5:7b-instruct-q4_K_M",
    "qwen2.5:7b",
    "llama3.1:8b-instruct-q4_K_M",
    "llama3.1:8b",
    "llama3.2:3b",
    "phi3:mini",
    "mistral:7b",
)


def _ollama_installed_models(base: str = _OLLAMA_LOOPBACK, timeout: float = 0.75) -> list[str]:
    """Return model names from a loopback Ollama tags endpoint, or []."""
    try:
        response = requests.get(f"{base.rstrip('/')}/api/tags", timeout=timeout)
        if not 200 <= response.status_code < 300:
            return []
        payload = response.json()
    except (requests.RequestException, ValueError, TypeError):
        return []
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return []
    names: list[str] = []
    for item in models:
        if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"]:
            names.append(item["name"])
    return names


def _pick_ollama_model(available: list[str], preferred: str | None = None) -> str | None:
    if not available:
        return None
    if preferred and preferred in available:
        return preferred
    # Exact preference first, then prefix matches (ollama may append :latest).
    lowered = {name.lower(): name for name in available}
    for candidate in _OLLAMA_MODEL_PREFERENCE:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
        prefix = candidate.lower().split(":")[0]
        for name_l, name in lowered.items():
            if name_l == candidate.lower() or name_l.startswith(prefix + ":"):
                return name
    return available[0]


def discover_ollama_backend() -> OpenAICompatibleBackend | None:
    """Auto-wire loopback Ollama when present and no explicit backend URL is set."""
    if os.getenv("VEYRA_OPENAI_COMPATIBLE_URL"):
        return None
    if os.getenv("VEYRA_DISABLE_OLLAMA_AUTODISCOVER", "").lower() in {"1", "true", "yes"}:
        return None
    available = _ollama_installed_models()
    model = _pick_ollama_model(available, os.getenv("VEYRA_OPENAI_COMPATIBLE_MODEL"))
    if not model:
        return None
    return OpenAICompatibleBackend(
        backend_id=os.getenv("VEYRA_OPENAI_COMPATIBLE_ID", "ollama-local"),
        base_url=f"{_OLLAMA_LOOPBACK}/v1",
        model=model,
        api_key=os.getenv("VEYRA_OPENAI_COMPATIBLE_API_KEY") or "ollama",
    )


def configured_openai_compatible_backend() -> OpenAICompatibleBackend | None:
    base_url = os.getenv("VEYRA_OPENAI_COMPATIBLE_URL")
    if not base_url:
        return discover_ollama_backend()
    model = os.getenv("VEYRA_OPENAI_COMPATIBLE_MODEL")
    if not model:
        raise ValueError(
            "VEYRA_OPENAI_COMPATIBLE_MODEL is required when "
            "VEYRA_OPENAI_COMPATIBLE_URL is configured"
        )
    return OpenAICompatibleBackend(
        backend_id=os.getenv("VEYRA_OPENAI_COMPATIBLE_ID", "openai-compatible"),
        base_url=base_url,
        model=model,
        api_key=os.getenv("VEYRA_OPENAI_COMPATIBLE_API_KEY"),
    )


def backend_catalog() -> list[dict[str, str | bool]]:
    backend = configured_openai_compatible_backend()
    if backend is None:
        return []
    identity = backend.identity
    return [
        {
            "id": identity.backend_id,
            "provider": identity.provider,
            "model": identity.model,
            "is_local": identity.is_local,
            "privacy_disclosure": identity.privacy_disclosure,
            "streaming": False,
        }
    ]
