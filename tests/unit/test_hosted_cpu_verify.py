from scripts.hosted_cpu_verify import evaluation_lineage


def test_evaluation_lineage_is_diagnostic_without_checkpoint_provenance():
    result = evaluation_lineage(
        {},
        {
            "manifest_sha256": "manifest",
            "documents": [{"normalized_content_sha256": "validation-doc"}],
        },
    )

    assert result["status"] == "diagnostic_only"
    assert result["training_document_count"] == 0
    assert result["document_overlap_count"] == 0


def test_evaluation_lineage_verifies_disjoint_documents_from_same_manifest():
    result = evaluation_lineage(
        {
            "dataset_manifest_sha256": "manifest",
            "tokenizer_sha256": "tokenizer",
            "training_document_hashes": ["training-doc"],
        },
        {
            "manifest_sha256": "manifest",
            "tokenizer_sha256": "tokenizer",
            "documents": [{"normalized_content_sha256": "validation-doc"}],
        },
    )

    assert result["status"] == "independent_held_out"
    assert result["training_document_count"] == 1
    assert result["validation_document_count"] == 1
    assert result["document_overlap_count"] == 0


def test_evaluation_lineage_rejects_document_overlap():
    result = evaluation_lineage(
        {
            "dataset_manifest_sha256": "manifest",
            "tokenizer_sha256": "tokenizer",
            "training_document_hashes": ["shared-doc"],
        },
        {
            "manifest_sha256": "manifest",
            "tokenizer_sha256": "tokenizer",
            "documents": [{"normalized_content_sha256": "shared-doc"}],
        },
    )

    assert result["status"] == "diagnostic_only"
    assert result["document_overlap_count"] == 1


def test_evaluation_lineage_rejects_tokenizer_mismatch():
    result = evaluation_lineage(
        {
            "dataset_manifest_sha256": "manifest",
            "tokenizer_sha256": "checkpoint-tokenizer",
            "training_document_hashes": ["training-doc"],
        },
        {
            "manifest_sha256": "manifest",
            "tokenizer_sha256": "validation-tokenizer",
            "documents": [{"normalized_content_sha256": "validation-doc"}],
        },
    )

    assert result["status"] == "diagnostic_only"
    assert result["tokenizer_matches"] is False
