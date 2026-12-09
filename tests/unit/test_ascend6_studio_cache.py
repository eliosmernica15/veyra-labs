"""Status requests are cached per session without caching errors or user data."""
from apps.studio.api_cache import STATUS_TTL_SECONDS, read_status


def test_status_cache_is_bounded_to_successful_status_and_expires():
    cache = {}
    calls = []

    def fetch():
        calls.append(1)
        return {"counter": len(calls)}

    assert read_status(cache, "/api/system", fetch, now=1) == {"counter": 1}
    assert read_status(cache, "/api/system", fetch, now=2) == {"counter": 1}
    assert read_status(cache, "/api/system", fetch, now=1 + STATUS_TTL_SECONDS) == {"counter": 2}
    assert read_status({}, "/api/system", fetch, now=2) == {"counter": 3}  # another session
    assert read_status(cache, "/api/memory", fetch, now=2) == {"counter": 4}
    assert read_status(cache, "/api/memory", fetch, now=2) == {"counter": 5}

    error_cache = {}
    assert "error" in read_status(error_cache, "/api/system", lambda: {"error": "down"}, now=1)
    assert error_cache == {}
    assert read_status(error_cache, "/api/system", fetch, now=2) == {"counter": 6}
