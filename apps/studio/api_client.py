from __future__ import annotations

import ipaddress
import json
import os
from collections.abc import Iterator, MutableMapping
from typing import Any
from urllib.parse import urlsplit

import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def _read_secret_api_key() -> str | None:
    try:
        value = st.secrets.get("veyra_api_key")
        if value is None:
            value = st.secrets.get("VEYRA_API_KEY")
    except StreamlitSecretNotFoundError:
        return None

    if value is not None and not isinstance(value, str):
        raise TypeError("Streamlit secret veyra_api_key must be a string")
    return value or None


def _api_key() -> str | None:
    return os.getenv("VEYRA_API_KEY") or _read_secret_api_key()


def _api_base_url() -> str:
    base_url = os.getenv("VEYRA_API_URL", "http://127.0.0.1:8000").rstrip("/")
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("VEYRA_API_URL must be an absolute HTTP(S) URL without credentials")
    return base_url


def _is_loopback(url: str) -> bool:
    hostname = urlsplit(url).hostname
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname or "").is_loopback
    except ValueError:
        return False


def _headers(url: str) -> dict[str, str]:
    key = _api_key()
    if urlsplit(url).scheme != "https" and not _is_loopback(url):
        raise ValueError("VEYRA_API_URL must use HTTPS for remote APIs")
    if key is None:
        return {}
    return {"Authorization": f"Bearer {key}"}


def _url(path: str) -> str:
    return f"{_api_base_url()}/{path.lstrip('/')}"


def api_get(path: str, *, timeout: float) -> requests.Response:
    url = _url(path)
    return requests.get(url, headers=_headers(url), timeout=timeout)


def api_post(
    path: str,
    *,
    timeout: float,
    json: dict[str, Any] | None = None,
) -> requests.Response:
    url = _url(path)
    return requests.post(url, headers=_headers(url), json=json, timeout=timeout)


def list_models(*, timeout: float = 5) -> dict[str, Any]:
    """Fetch the unified model catalog from ``GET /v1/models``."""
    response = api_get("/v1/models", timeout=timeout)
    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("Backend returned invalid JSON for the model catalog") from exc
    if not isinstance(payload, dict):
        raise ValueError("Backend returned an unexpected model catalog")
    return payload


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def _error_text(error: Any) -> str:
    if isinstance(error, dict):
        message = error.get("message") or error.get("detail")
        if message:
            return str(message)
    if error:
        return str(error)
    return "The backend reported a streaming error."


def _record_meta(meta: MutableMapping[str, Any] | None, event: Any) -> None:
    if meta is None or not isinstance(event, dict):
        return
    model = event.get("model")
    if isinstance(model, str) and model:
        meta["model"] = model
    usage = event.get("usage")
    if isinstance(usage, dict):
        meta["usage"] = usage
    timings = event.get("timings") or event.get("metrics") or event.get("timing")
    if isinstance(timings, dict):
        meta["timings"] = timings
    choices = event.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        finish_reason = choices[0].get("finish_reason")
        if finish_reason:
            meta["finish_reason"] = finish_reason


def _completion_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    choice = choices[0]
    message = choice.get("message")
    if isinstance(message, dict):
        return _content_text(message.get("content"))
    return _content_text(choice.get("text"))


def chat_completions_stream(
    payload: dict[str, Any],
    *,
    timeout: float = 120,
    meta: MutableMapping[str, Any] | None = None,
) -> Iterator[str]:
    """Stream text deltas from ``POST /v1/chat/completions``.

    ``meta`` is filled in place with the model, usage, timing and finish reason
    reported by the backend so the caller can display them after streaming.
    """
    url = _url("/v1/chat/completions")
    request_body = dict(payload)
    request_body["stream"] = True
    response = requests.post(
        url,
        headers=_headers(url),
        json=request_body,
        timeout=timeout,
        stream=True,
    )
    try:
        response.raise_for_status()
        headers = getattr(response, "headers", None) or {}
        content_type = str(headers.get("content-type", "")).lower()
        if "text/event-stream" not in content_type:
            try:
                data = response.json()
            except ValueError as exc:
                raise ValueError("Backend returned an invalid chat completion") from exc
            _record_meta(meta, data)
            text = _completion_text(data)
            if text:
                yield text
            return
        for raw_line in response.iter_lines():
            if raw_line is None:
                continue
            line = (
                raw_line.decode("utf-8", errors="replace")
                if isinstance(raw_line, bytes)
                else raw_line
            )
            line = line.strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("error"):
                raise ValueError(_error_text(event["error"]))
            _record_meta(meta, event)
            choices = event.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                text = _content_text(delta.get("content"))
            else:
                message = choice.get("message")
                text = _content_text(message.get("content")) if isinstance(message, dict) else ""
            if text:
                yield text
    finally:
        response.close()
