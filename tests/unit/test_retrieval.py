import pytest

from ml.retrieval import LocalDocumentIndex


def _add_document(
    index: LocalDocumentIndex,
    *,
    source_id: str,
    text: str,
    review_status: str = "approved",
) -> dict[str, str | int]:
    return index.add_document(
        source_id=source_id,
        title=f"Title {source_id}",
        source_uri=f"docs/{source_id}.md",
        license="CC-BY-4.0",
        source_version="v1",
        category="technical",
        text=text,
        review_status=review_status,
    )


def test_index_returns_approved_source_attributions(tmp_path) -> None:
    index = LocalDocumentIndex(tmp_path / "retrieval.sqlite3")
    _add_document(
        index,
        source_id="guide-1",
        text="A verified guide explains tokenizer round-trip behavior.",
    )

    results = index.search("tokenizer behavior")

    assert len(results) == 1
    result = results[0]
    assert result.source_id == "guide-1"
    assert result.title == "Title guide-1"
    assert result.source_uri == "docs/guide-1.md"
    assert result.license == "CC-BY-4.0"
    assert len(result.content_sha256) == 64
    assert "tokenizer" in result.text


def test_unreviewed_documents_are_excluded_by_default(tmp_path) -> None:
    index = LocalDocumentIndex(tmp_path / "retrieval.sqlite3")
    _add_document(
        index,
        source_id="pending-1",
        text="Unique pending phrase: quasar-needle-417.",
        review_status="pending",
    )

    assert index.search("quasar-needle-417") == []
    assert len(index.search("quasar-needle-417", include_unreviewed=True)) == 1


def test_document_add_is_idempotent_but_rejects_changed_content(tmp_path) -> None:
    index = LocalDocumentIndex(tmp_path / "retrieval.sqlite3")
    first = _add_document(index, source_id="stable", text="stable source content")

    assert _add_document(index, source_id="stable", text="stable source content") == first
    with pytest.raises(ValueError, match="different content"):
        _add_document(index, source_id="stable", text="changed source content")
    assert len(index.list_documents()) == 1


def test_delete_removes_document_and_search_chunks(tmp_path) -> None:
    index = LocalDocumentIndex(tmp_path / "retrieval.sqlite3")
    _add_document(index, source_id="remove-me", text="distinctive deletion phrase")

    assert index.delete_document("remove-me")
    assert not index.delete_document("remove-me")
    assert index.search("distinctive deletion") == []


@pytest.mark.parametrize(
    ("source_id", "review_status"),
    [
        ("../outside", "approved"),
        ("valid", "automatic"),
    ],
)
def test_index_rejects_invalid_source_ids_and_review_status(
    tmp_path,
    source_id: str,
    review_status: str,
) -> None:
    index = LocalDocumentIndex(tmp_path / "retrieval.sqlite3")

    with pytest.raises(ValueError):
        _add_document(
            index,
            source_id=source_id,
            text="content",
            review_status=review_status,
        )


def test_search_bounds_query_and_result_count(tmp_path) -> None:
    index = LocalDocumentIndex(tmp_path / "retrieval.sqlite3")
    _add_document(index, source_id="one", text="keyword appears here")

    with pytest.raises(ValueError, match="limit"):
        index.search("keyword", limit=51)
    with pytest.raises(ValueError, match="empty"):
        index.search("   ")
    assert index.search('keyword " OR * --')  # Operators are treated as search terms.
