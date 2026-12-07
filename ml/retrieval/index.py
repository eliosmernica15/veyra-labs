from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

_SCHEMA_VERSION = 1
_MAX_DOCUMENT_CHARS = 5_000_000
_MAX_CHUNK_CHARS = 1_200
_CHUNK_OVERLAP_CHARS = 150
_SOURCE_ID = re.compile(r"^[A-Za-z0-9._:-]{1,200}$")
_TOKEN = re.compile(r"\w+", flags=re.UNICODE)


@dataclass(frozen=True)
class RetrievedChunk:
    source_id: str
    title: str
    source_uri: str
    license: str
    source_version: str
    content_sha256: str
    chunk_index: int
    text: str
    score: float


class LocalDocumentIndex:
    """SQLite FTS5 keyword index with source metadata and approval filtering."""

    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def add_document(
        self,
        *,
        source_id: str,
        title: str,
        source_uri: str,
        license: str,
        source_version: str,
        category: str,
        text: str,
        review_status: str,
    ) -> dict[str, str | int]:
        metadata = {
            "title": title,
            "source_uri": source_uri,
            "license": license,
            "source_version": source_version,
            "category": category,
        }
        if not _SOURCE_ID.fullmatch(source_id):
            raise ValueError("source_id must contain 1-200 safe identifier characters")
        if any(not isinstance(value, str) or not value.strip() for value in metadata.values()):
            raise ValueError("Document title, source, license, version, and category are required")
        if review_status not in {"pending", "approved", "rejected"}:
            raise ValueError("review_status must be pending, approved, or rejected")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Document text must not be empty")
        if len(text) > _MAX_DOCUMENT_CHARS:
            raise ValueError(f"Document text exceeds {_MAX_DOCUMENT_CHARS} characters")

        normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        content_sha256 = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        chunks = list(_chunk_document(normalized))
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT content_sha256 FROM documents WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            if existing is not None:
                if existing[0] == content_sha256:
                    return {
                        "source_id": source_id,
                        "content_sha256": content_sha256,
                        "chunk_count": len(chunks),
                    }
                raise ValueError(
                    "source_id already exists with different content; delete it before re-indexing"
                )

            connection.execute(
                """
                INSERT INTO documents (
                    source_id, title, source_uri, license, source_version, category,
                    content_sha256, review_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    title.strip(),
                    source_uri.strip(),
                    license.strip(),
                    source_version.strip(),
                    category.strip(),
                    content_sha256,
                    review_status,
                ),
            )
            for chunk_index, chunk in enumerate(chunks):
                cursor = connection.execute(
                    "INSERT INTO chunks (source_id, chunk_index, text) VALUES (?, ?, ?)",
                    (source_id, chunk_index, chunk),
                )
                connection.execute(
                    """
                    INSERT INTO chunks_fts (rowid, content, source_id, title)
                    VALUES (?, ?, ?, ?)
                    """,
                    (cursor.lastrowid, chunk, source_id, title.strip()),
                )

        return {
            "source_id": source_id,
            "content_sha256": content_sha256,
            "chunk_count": len(chunks),
        }

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        include_unreviewed: bool = False,
    ) -> list[RetrievedChunk]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must not be empty")
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50")
        terms = _TOKEN.findall(query)[:20]
        if not terms:
            return []
        match_query = " OR ".join(f'"{term}"' for term in terms)
        review_filter = "" if include_unreviewed else "AND documents.review_status = 'approved'"
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT documents.source_id, documents.title, documents.source_uri,
                       documents.license, documents.source_version,
                       documents.content_sha256, chunks.chunk_index, chunks.text,
                       bm25(chunks_fts) AS score
                FROM chunks_fts
                JOIN chunks ON chunks.id = chunks_fts.rowid
                JOIN documents ON documents.source_id = chunks.source_id
                WHERE chunks_fts MATCH ? {review_filter}
                ORDER BY score ASC, documents.source_id ASC, chunks.chunk_index ASC
                LIMIT ?
                """,
                (match_query, limit),
            ).fetchall()
        return [
            RetrievedChunk(
                source_id=row[0],
                title=row[1],
                source_uri=row[2],
                license=row[3],
                source_version=row[4],
                content_sha256=row[5],
                chunk_index=row[6],
                text=row[7],
                score=float(row[8]),
            )
            for row in rows
        ]

    def delete_document(self, source_id: str) -> bool:
        with self._connect() as connection:
            connection.execute("DELETE FROM chunks_fts WHERE source_id = ?", (source_id,))
            cursor = connection.execute(
                "DELETE FROM documents WHERE source_id = ?",
                (source_id,),
            )
            return cursor.rowcount > 0

    def set_review_status(
        self,
        source_id: str,
        review_status: str,
    ) -> str:
        if review_status not in {"pending", "approved", "rejected"}:
            raise ValueError("review_status must be pending, approved, or rejected")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE documents SET review_status = ? WHERE source_id = ?",
                (review_status, source_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(source_id)
        return review_status

    def list_documents(self) -> list[dict[str, str | int]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT source_id, title, source_uri, license, source_version, category,
                       content_sha256, review_status,
                       (SELECT COUNT(*) FROM chunks WHERE chunks.source_id = documents.source_id)
                FROM documents
                ORDER BY title COLLATE NOCASE, source_id
                """
            ).fetchall()
        return [
            {
                "source_id": row[0],
                "title": row[1],
                "source_uri": row[2],
                "license": row[3],
                "source_version": row[4],
                "category": row[5],
                "content_sha256": row[6],
                "review_status": row[7],
                "chunk_count": row[8],
            }
            for row in rows
        ]

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=5)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > _SCHEMA_VERSION:
                raise RuntimeError(
                    f"Retrieval database version {version} is newer than supported "
                    f"version {_SCHEMA_VERSION}"
                )
            if version == 0:
                connection.executescript(
                    """
                    CREATE TABLE documents (
                        source_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        source_uri TEXT NOT NULL,
                        license TEXT NOT NULL,
                        source_version TEXT NOT NULL,
                        category TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        review_status TEXT NOT NULL
                            CHECK (review_status IN ('pending', 'approved', 'rejected'))
                    );
                    CREATE TABLE chunks (
                        id INTEGER PRIMARY KEY,
                        source_id TEXT NOT NULL REFERENCES documents(source_id) ON DELETE CASCADE,
                        chunk_index INTEGER NOT NULL,
                        text TEXT NOT NULL,
                        UNIQUE (source_id, chunk_index)
                    );
                    CREATE VIRTUAL TABLE chunks_fts USING fts5(
                        content,
                        source_id UNINDEXED,
                        title UNINDEXED
                    );
                    PRAGMA user_version = 1;
                    """
                )


def _chunk_document(text: str) -> Iterator[str]:
    start = 0
    while start < len(text):
        end = min(start + _MAX_CHUNK_CHARS, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + _MAX_CHUNK_CHARS // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        if end >= len(text):
            break
        start = max(start + 1, end - _CHUNK_OVERLAP_CHARS)
