"""Shared generate helpers — prefer loopback/frontier OpenAI-compatible backends."""
from __future__ import annotations

from typing import Any, Callable

from services.api.backends import BackendError, configured_openai_compatible_backend

GenerateFn = Callable[[str], str]


def prefer_openai_compatible_generate(
    *,
    max_tokens: int = 256,
    temperature: float = 0.7,
    timeout: float = 90.0,
) -> tuple[GenerateFn | None, dict[str, Any] | None]:
    """Return (generate_fn, identity) when an OpenAI-compatible backend is configured/autodiscovered."""
    backend = configured_openai_compatible_backend()
    if backend is None:
        return None, None

    def _generate(prompt: str) -> str:
        result = backend.generate(
            prompt,
            max_tokens=max(1, min(int(max_tokens), 2048)),
            temperature=float(temperature),
            timeout=timeout,
        )
        return str(result.get("output") or "")

    identity = {
        "backend_id": backend.identity.backend_id,
        "provider": backend.identity.provider,
        "model": backend.identity.model,
        "is_local": backend.identity.is_local,
        "privacy_disclosure": backend.identity.privacy_disclosure,
        "tier": "quantized_or_frontier",
    }
    return _generate, identity


def generate_with_best_backend(
    prompt: str,
    *,
    max_tokens: int = 256,
    temperature: float = 0.7,
    force_local_prime: bool = False,
    local_fallback: GenerateFn | None = None,
) -> dict[str, Any]:
    """Prefer Ollama/frontier; optionally fall back to a local Prime generate_fn."""
    if not force_local_prime:
        try:
            gen, identity = prefer_openai_compatible_generate(
                max_tokens=max_tokens, temperature=temperature
            )
            if gen is not None and identity is not None:
                output = gen(prompt)
                return {
                    "output": output,
                    "backend": identity,
                    "model": identity["model"],
                    "source": "openai_compatible",
                }
        except BackendError as exc:
            if local_fallback is None:
                raise
            output = local_fallback(prompt)
            return {
                "output": output,
                "backend": None,
                "model": "veyra-prime-fallback",
                "source": "local_prime_fallback",
                "warning": f"OpenAI-compatible backend failed ({exc}); used local Prime fallback.",
            }

    if local_fallback is None:
        raise RuntimeError("No inference backend available")
    output = local_fallback(prompt)
    return {
        "output": output,
        "backend": None,
        "model": "veyra-prime",
        "source": "local_prime",
    }
