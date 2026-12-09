"""Short per-session cache for read-only Studio status panels.

Streamlit executes every tab on each interaction. Cache only known status
endpoints, never user memory, search, chat, or POST responses. Callers own
and isolate the cache; errors are not cached.
"""
from __future__ import annotations

import time
from typing import Any, Callable, MutableMapping

STATUS_PATHS = frozenset({
    "/api/system", "/api/checkpoints", "/api/registry", "/api/training/config",
    "/api/foundations", "/api/evaluations", "/api/hardware",
})
STATUS_TTL_SECONDS = 15.0


def read_status(cache: MutableMapping[str, Any], path: str, fetch: Callable[[], Any], *,
                now: float | None = None) -> Any:
    """Fetch or reuse a successful status, expiring it after 15 seconds."""
    if path not in STATUS_PATHS:
        return fetch()
    timestamp = time.monotonic() if now is None else now
    entry = cache.get(path)
    if entry is not None and 0 <= timestamp - entry[0] < STATUS_TTL_SECONDS:
        return entry[1]
    result = fetch()
    if isinstance(result, dict) and "error" not in result:
        cache[path] = (timestamp, result)
    else:
        cache.pop(path, None)
    return result
