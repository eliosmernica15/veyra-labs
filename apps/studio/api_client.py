from __future__ import annotations

import ipaddress
import os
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
