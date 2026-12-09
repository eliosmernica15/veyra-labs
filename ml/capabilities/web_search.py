"""Web search tool protocol — provider-agnostic interface."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol


SEARCH_RE = re.compile(r"<<<SEARCH>>>\s*(\{.*?\})\s*<<<END_SEARCH>>>", re.DOTALL)


@dataclass(frozen=True)
class SearchQuery:
    query: str
    max_results: int = 5


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str


class SearchProvider(Protocol):
    def search(self, query: SearchQuery) -> list[SearchHit]: ...


class NullSearchProvider:
    """Default provider — returns empty results (offline-safe)."""

    def search(self, query: SearchQuery) -> list[SearchHit]:
        return []


class LocalCorpusSearchProvider:
    """Search over in-memory documents instead of the live web."""

    def __init__(self, documents: list[dict[str, str]] | None = None):
        self.documents = documents or []

    def search(self, query: SearchQuery) -> list[SearchHit]:
        tokens = set(query.query.casefold().split())
        scored: list[tuple[int, dict[str, str]]] = []
        for doc in self.documents:
            hay = f"{doc.get('title', '')} {doc.get('snippet', '')}".casefold()
            score = sum(1 for token in tokens if token in hay)
            if score:
                scored.append((score, doc))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits = []
        for _, doc in scored[: query.max_results]:
            hits.append(
                SearchHit(
                    title=doc.get("title", "untitled"),
                    url=doc.get("url", "local://doc"),
                    snippet=doc.get("snippet", ""),
                )
            )
        return hits


def parse_search_requests(text: str) -> list[SearchQuery]:
    requests: list[SearchQuery] = []
    for match in SEARCH_RE.finditer(text):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("query"), str):
            continue
        max_results = int(payload.get("max_results", 5))
        requests.append(SearchQuery(query=payload["query"].strip(), max_results=max_results))
    return requests


def format_search_results(hits: list[SearchHit]) -> str:
    payload = [{"title": h.title, "url": h.url, "snippet": h.snippet} for h in hits]
    return "<<<SEARCH_RESULT>>>\n" + json.dumps(payload, ensure_ascii=False) + "\n<<<END_SEARCH_RESULT>>>"


def search_preamble() -> str:
    return (
        "To search, emit:\n"
        '<<<SEARCH>>>{"query":"...","max_results":5}<<<END_SEARCH>>>\n'
        "Results are injected only when a provider is configured and approved."
    )
