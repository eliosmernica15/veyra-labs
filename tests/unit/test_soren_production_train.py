#!/usr/bin/env python3
"""Tests for the WP50 production streaming training path (no network).

Covers the streaming consumer (dedup / withdrawal / cursor arithmetic with
fake records), resume tokenizer reuse selection, corpus-source refusals,
NOTICE generation, and checkpoint metadata cursor fields.
"""
from __future__ import annotations

import pytest

from ml.data.corpus_sources import get_source
from ml.data.withdrawal import WithdrawalLedger, normalized_content_sha256
from scripts.free_remote_train import (
    ARCH_CHOICES,
    _upload_order,
    build_notice,
    run_upload_with_retries,
    build_training_config,
    consume_streamed_records,
    corpus_metadata_fields,
    cumulative_touched_windows,
    cursor_after_consumed_tokens,
    cursor_after_touched_windows,
    prefix_bytes_at_cursor,
    remaining_window_order,
    effective_corpus_offset,
    main,
    resolve_pinned_tokenizer_path,
    select_tokenizer_mode,
    shuffled_window_order,
    source_attribution,
    token_spans_for_texts,
    validate_stream_corpus_args,
    warmup_cosine_lr,
    write_notice_files,
)
from scripts.free_training_loop import dispatch_command


def _long(word: str) -> str:
    return (word + " ") * 120  # > STREAM_MIN_CHARS (200)


def test_streaming_consumer_dedup_short_withdrawn_cursor(tmp_path):
    source = get_source("finemath-4plus")
    kept_a, kept_b, withdrawn = _long("alpha"), _long("beta"), _long("gamma")
    ledger = WithdrawalLedger(tmp_path / "ledger.jsonl")
    ledger.record_request(
        normalized_content_sha256(withdrawn),
        source_id="finemath-4plus",
        reason="test withdrawal",
        requester="unit-test",
        timestamp="2026-12-27T00:00:00Z",
    )
    records = [
        {"text": _long("skipped")},   # consumed by offset=1
        {"text": kept_a},
        {"text": kept_a},             # duplicate (within run)
        {"text": "too short"},
        {"text": withdrawn},          # withdrawn via real ledger denylist
        {"text": kept_b},
    ]
    texts, stats = consume_streamed_records(source, records, offset=1, max_bytes=10**9, ledger=ledger)
    assert texts == [kept_a, kept_b]
    assert stats["kept"] == 2
    assert stats["duplicate"] == 1
    assert stats["short"] == 1
    assert stats["withdrawn"] == 1
    assert stats["seen_this_run"] == 5
    assert stats["records_skipped"] == 1
    # Cursor = offset + every post-offset record that got a keep/drop decision.
    assert stats["cursor_records"] == 6
    assert stats["bytes_kept_this_run"] == len(kept_a.encode()) + len(kept_b.encode())


def test_streaming_consumer_fake_is_withdrawn_ledger():
    source = get_source("smollm-cosmopedia-v2")
    target = _long("target")

    class FakeLedger:
        def is_withdrawn(self, digest: str) -> bool:
            from scripts.free_remote_train import _document_hash

            return digest == _document_hash(target)

    texts, stats = consume_streamed_records(
        source, [{"text": target}, {"text": _long("ok")}], max_bytes=10**9, ledger=FakeLedger()
    )
    assert stats["withdrawn"] == 1 and texts == [_long("ok")]


def test_cursor_cap_boundary_record_not_lost_and_chaining():
    """The record that hits the byte cap stays unconsumed: next slice re-reads it."""
    source = get_source("finemath-4plus")
    docs = [_long("one"), _long("two"), _long("three")]
    records = [{"text": d} for d in docs]
    cap = len(docs[0].encode())  # fits exactly one document

    texts1, stats1 = consume_streamed_records(source, records, offset=0, max_bytes=cap)
    assert texts1 == [docs[0]]
    assert stats1["cursor_records"] == 1  # docs[1] NOT counted: resume re-reads it
    assert stats1["record_cursors"] == [(0, 1)]

    texts2, stats2 = consume_streamed_records(source, records, offset=stats1["cursor_records"], max_bytes=cap)
    assert texts2 == [docs[1]]
    assert stats2["cursor_records"] == 2
    assert stats2["record_cursors"] == [(1, 2)]

    texts3, stats3 = consume_streamed_records(source, records, offset=stats2["cursor_records"], max_bytes=10**9)
    assert texts3 == [docs[2]]
    assert stats3["cursor_records"] == 3
    assert texts1 + texts2 + texts3 == docs  # chaining is disjoint and complete


def test_streaming_consumer_stall_timeout():
    # WP74: a stalled HF streaming next() hung run 53225969615 silently for
    # ~79 min (output stopped mid-consume, no traceback). The SIGALRM-based
    # per-record timeout must raise with progress context instead.
    import signal as _signal
    import time as _time

    if not hasattr(_signal, "SIGALRM"):
        pytest.skip("SIGALRM unavailable on this platform")
    source = get_source("finemath-4plus")

    def _stalling():
        yield {"text": _long("first")}
        _time.sleep(5)
        yield {"text": _long("second")}

    with pytest.raises(TimeoutError, match="stalled"):
        consume_streamed_records(source, _stalling(), offset=0, max_bytes=10**9, stall_timeout_s=0.2)


def test_consumed_token_cursor_never_skips_unseen_documents():
    """A short run that only touched early windows must not advance past unseen docs."""

    class _Tok:
        def encode(self, text):
            class _Enc:
                ids = [1] * len(text.split())

            return _Enc()

    texts = ["a b c d", "e f g h", "i j k l"]
    ids, spans = token_spans_for_texts(texts, _Tok(), eos_token_id=99)
    # Each doc: 4 word tokens + EOS.
    assert spans == [(0, 5), (5, 10), (10, 15)] and len(ids) == 15
    record_spans = [(10, 11), (11, 12), (12, 13)]
    # Nothing consumed -> cursor stays at the loaded offset.
    assert cursor_after_consumed_tokens(
        offset=10, record_spans=record_spans, document_spans=spans, consumed_end=0
    ) == 10
    # First document fully consumed (end=5) -> cursor advances past it only.
    assert cursor_after_consumed_tokens(
        offset=10, record_spans=record_spans, document_spans=spans, consumed_end=5
    ) == 11
    # Mid-second-document (shuffled consumption reached it): cursor stays at
    # that document so the next run re-reads it whole instead of skipping.
    assert cursor_after_consumed_tokens(
        offset=10, record_spans=record_spans, document_spans=spans, consumed_end=7
    ) == 11
    # All consumed -> full loaded cursor.
    assert cursor_after_consumed_tokens(
        offset=10, record_spans=record_spans, document_spans=spans, consumed_end=15
    ) == 13
    # Legacy fallback without spans: offset + kept count.
    assert cursor_after_consumed_tokens(
        offset=10, record_spans=None, document_spans=spans, consumed_end=0
    ) == 13


def test_touched_window_cursor_under_shuffled_consumption():
    """Shuffled touches must not let the cursor jump over untrained docs."""
    spans = [(0, 5), (5, 10), (10, 15)]  # one doc per seq=5 window
    record_spans = [(10, 11), (11, 12), (12, 13)]
    kw = dict(offset=10, record_spans=record_spans, document_spans=spans, seq_len=5)
    # Only the last window touched: a prefix cursor would jump to 13; the
    # touched-window cursor must stay at the slice start.
    assert cursor_after_touched_windows(touched_windows={2}, **kw) == 10
    # First doc fully touched, second untouched: advance past doc 0 only,
    # even though window 2 (doc 2) was also touched.
    assert cursor_after_touched_windows(touched_windows={0, 2}, **kw) == 11
    # All windows touched: full loaded slice.
    assert cursor_after_touched_windows(touched_windows={0, 1, 2}, **kw) == 13
    # Nothing touched: stay at offset.
    assert cursor_after_touched_windows(touched_windows=set(), **kw) == 10


def test_touched_window_cursor_document_spanning_windows():
    # Doc 0 spans windows 0-1 (seq=4), doc 1 lies in window 2.
    spans = [(0, 7), (7, 12)]
    record_spans = [(0, 1), (1, 2)]
    kw = dict(offset=0, record_spans=record_spans, document_spans=spans, seq_len=4)
    # Only one of doc 0's two windows touched: not fully consumed.
    assert cursor_after_touched_windows(touched_windows={1, 2}, **kw) == 0
    assert cursor_after_touched_windows(touched_windows={0, 1}, **kw) == 1
    assert cursor_after_touched_windows(touched_windows={0, 1, 2}, **kw) == 2
    # Legacy fallback without record spans: offset + kept count.
    assert cursor_after_touched_windows(
        offset=3, record_spans=None, document_spans=spans, touched_windows=set(), seq_len=4
    ) == 5


def test_streaming_consumer_records_parallel_byte_lengths():
    source = get_source("finemath-4plus")
    a, b = _long("alpha"), _long("beta")
    records = [{"text": a}, {"text": "short"}, {"text": b}]
    texts, stats = consume_streamed_records(source, records, offset=0, max_bytes=10**9)
    assert texts == [a, b]
    assert stats["record_cursors"] == [(0, 1), (2, 3)]
    assert stats["record_bytes"] == [len(a.encode()), len(b.encode())]
    assert prefix_bytes_at_cursor(stats["record_cursors"], stats["record_bytes"], 1) == len(a.encode())


def test_build_training_config_architectures():
    dense = build_training_config("soren125m", vocab_size=32768, seq_len=512)
    assert dense.architecture_version == "veyra-007"
    assert dense.param_estimate() == 124278528
    assert dense.active_params_per_token() == 121917696
    assert dense.context_length == 512 and dense.num_routed_experts == 0

    moe = build_training_config("moe350m", vocab_size=32768, seq_len=512)
    assert moe.architecture_version == "veyra-007-moe"
    assert moe.param_estimate() == 349075200
    assert moe.active_params_per_token() == 144994560
    assert moe.num_shared_experts == 1 and moe.num_routed_experts == 8
    assert moe.context_length == 512

    with pytest.raises(ValueError, match="unknown --arch"):
        build_training_config("bogus", vocab_size=32768, seq_len=512)
    with pytest.raises(ValueError, match="must be >= 1"):
        build_training_config("moe350m", vocab_size=0, seq_len=512)
    assert set(ARCH_CHOICES) == {"soren125m", "moe350m"}


def test_upload_order_manifest_last(tmp_path):
    # Regression (WP70): uploading manifest.json before the weights it
    # hashes poisoned soren-moe350-v0.3 when the final upload was cut short.
    for name in ("manifest.json", "model.safetensors", "metadata.json", "optimizer.pt"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    ordered = [p.name for p in _upload_order(tmp_path)]
    assert ordered[-1] == "manifest.json"
    assert set(ordered) == {"manifest.json", "model.safetensors", "metadata.json", "optimizer.pt"}


def test_upload_retries_then_succeeds_and_exhausts():
    import subprocess as _sp

    sleeps: list[float] = []
    calls = {"n": 0}

    def flaky(cmd, check=True, env=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _sp.CalledProcessError(1, cmd)
        return None

    used = run_upload_with_retries(
        ["hf", "upload"], attempts=4, base_delay_s=7.0,
        _run=flaky, _sleep=sleeps.append,
    )
    assert used == 3 and calls["n"] == 3
    assert sleeps == [7.0, 14.0]

    def always_fail(cmd, check=True, env=None):
        raise _sp.CalledProcessError(403, cmd)

    with pytest.raises(_sp.CalledProcessError):
        run_upload_with_retries(
            ["hf", "upload"], attempts=2, base_delay_s=1.0,
            _run=always_fail, _sleep=lambda _s: None,
        )


def test_remaining_window_order_excludes_touched_and_is_deterministic():
    order = remaining_window_order(10, touched={1, 4, 9}, seed=7)
    assert sorted(order) == [0, 2, 3, 5, 6, 7, 8]
    assert order == remaining_window_order(10, touched={1, 4, 9}, seed=7)
    assert remaining_window_order(3, touched={0, 1, 2}, seed=7) == []


def test_prefix_bytes_at_cursor():
    spans = [(10, 11), (11, 12), (12, 13)]
    sizes = [100, 250, 40]
    assert prefix_bytes_at_cursor(spans, sizes, 10) == 0
    assert prefix_bytes_at_cursor(spans, sizes, 11) == 100
    assert prefix_bytes_at_cursor(spans, sizes, 12) == 350
    assert prefix_bytes_at_cursor(spans, sizes, 99) == 390
    assert prefix_bytes_at_cursor(None, sizes, 99) == 0


def test_cumulative_touched_windows_slice_identity():
    training = {
        "corpus_offset": 16823,
        "corpus_loaded_cursor_records": 33674,
        "tokens_loaded": 13578588,
        "windows_touched_cumulative": [0, 5, 5, 999999, -1],
    }
    kw = dict(offset=16823, loaded_cursor=33674, tokens_loaded=13578588, num_windows=26500)
    assert cumulative_touched_windows(training, **kw) == {0, 5}
    # Any identity mismatch (different slice) resets the epoch state.
    assert cumulative_touched_windows(training, **{**kw, "offset": 0}) == set()
    assert cumulative_touched_windows(training, **{**kw, "loaded_cursor": 1}) == set()
    assert cumulative_touched_windows(training, **{**kw, "tokens_loaded": 1}) == set()
    assert cumulative_touched_windows(None, **kw) == set()
    assert cumulative_touched_windows({}, **kw) == set()


def test_shuffled_window_order_is_permutation_and_deterministic():
    first = shuffled_window_order(10, 42)
    second = shuffled_window_order(10, 42)
    assert sorted(first) == list(range(10))
    assert first == second
    assert shuffled_window_order(0, 42) == []


def test_warmup_cosine_lr_shape():
    kw = dict(total_steps=100, warmup_steps=10, peak_lr=1e-3, min_lr_ratio=0.1)
    assert warmup_cosine_lr(0, **kw) == pytest.approx(1e-4)
    assert warmup_cosine_lr(9, **kw) == pytest.approx(1e-3)
    assert warmup_cosine_lr(50, **kw) > warmup_cosine_lr(99, **kw)
    assert warmup_cosine_lr(100, **kw) == pytest.approx(1e-4)
    # No warmup: starts at peak and decays to the floor.
    assert warmup_cosine_lr(0, total_steps=10, warmup_steps=0, peak_lr=2e-3) == pytest.approx(2e-3)


def test_streaming_offset_beyond_end_keeps_nothing():
    source = get_source("finemath-4plus")
    texts, stats = consume_streamed_records(source, [{"text": _long("x")}], offset=5, max_bytes=10**9)
    assert texts == []
    assert stats["records_skipped"] == 1
    assert stats["cursor_records"] == 5  # stays at requested offset; main() refuses empty texts


class _SkippableStream:
    """Fake datasets-style stream exposing skip(n) (whole-shard skip)."""

    def __init__(self, rows):
        self._rows = rows
        self.skip_calls = []

    def __iter__(self):
        return iter(self._rows)

    def skip(self, n):
        self.skip_calls.append(n)
        return iter(self._rows[n:])


def test_streaming_consumer_prefers_dataset_level_skip():
    source = get_source("finemath-4plus")
    rows = [{"text": _long(w)} for w in ("zero", "one", "two", "three")]
    stream = _SkippableStream(rows)
    texts, stats = consume_streamed_records(source, stream, offset=2, max_bytes=10**9)
    assert stream.skip_calls == [2]
    assert texts == [rows[2]["text"], rows[3]["text"]]
    assert stats["records_skipped"] == 2
    assert stats["cursor_records"] == 4
    assert stats["record_cursors"] == [(2, 3), (3, 4)]


def test_streaming_consumer_falls_back_when_skip_raises():
    source = get_source("finemath-4plus")
    rows = [{"text": _long(w)} for w in ("zero", "one", "two")]

    class _BrokenSkip(_SkippableStream):
        def skip(self, n):
            raise RuntimeError("skip unsupported")

    texts, stats = consume_streamed_records(source, _BrokenSkip(rows), offset=1, max_bytes=10**9)
    assert texts == [rows[1]["text"], rows[2]["text"]]
    assert stats["records_skipped"] == 1
    assert stats["cursor_records"] == 3


def test_validate_stream_refusals():
    with pytest.raises(ValueError, match="requires --corpus-source"):
        validate_stream_corpus_args(stream_corpus=True, tokenizer_path="tok", license_review_ref="r1")
    with pytest.raises(ValueError, match="requires --tokenizer-path"):
        validate_stream_corpus_args(stream_corpus=True, corpus_source="finemath-4plus", license_review_ref="r1")
    with pytest.raises(ValueError, match="SOREN_LICENSE_REVIEW_REF"):
        validate_stream_corpus_args(
            stream_corpus=True, corpus_source="finemath-4plus", tokenizer_path="tok"
        )
    with pytest.raises(ValueError, match="requires --stream-corpus"):
        validate_stream_corpus_args(corpus_source="finemath-4plus", tokenizer_path="tok", license_review_ref="r1")
    with pytest.raises(ValueError, match="--corpus-offset"):
        validate_stream_corpus_args(stream_corpus=True, corpus_source="finemath-4plus",
                                    tokenizer_path="tok", license_review_ref="r1", corpus_offset=-1)
    with pytest.raises(ValueError, match="--corpus-max-mb"):
        validate_stream_corpus_args(stream_corpus=True, corpus_source="finemath-4plus",
                                    tokenizer_path="tok", license_review_ref="r1", corpus_max_mb=0)
    # Valid streaming config and plain repo mode both pass.
    validate_stream_corpus_args(stream_corpus=True, corpus_source="finemath-4plus",
                                tokenizer_path="tok", license_review_ref="r1")
    validate_stream_corpus_args()


def test_main_refuses_corpus_source_without_tokenizer_or_review(tmp_path, monkeypatch):
    monkeypatch.delenv("SOREN_LICENSE_REVIEW_REF", raising=False)
    # No tokenizer path (and validation happens before any clone/download).
    rc = main(["--stream-corpus", "--corpus-source", "finemath-4plus",
               "--license-review-ref", "review-x", "--workdir", str(tmp_path / "w"), "--no-upload"])
    assert rc == 2
    # Tokenizer present but review ref missing everywhere.
    rc = main(["--stream-corpus", "--corpus-source", "finemath-4plus",
               "--tokenizer-path", "some/release", "--workdir", str(tmp_path / "w"), "--no-upload"])
    assert rc == 2
    # Unknown catalog key refused before cloning.
    rc = main(["--stream-corpus", "--corpus-source", "no-such-key",
               "--tokenizer-path", "some/release", "--license-review-ref", "review-x",
               "--workdir", str(tmp_path / "w"), "--no-upload"])
    assert rc == 2
    # Non-streamable catalog entry refused.
    rc = main(["--stream-corpus", "--corpus-source", "pile",
               "--tokenizer-path", "some/release", "--license-review-ref", "review-x",
               "--workdir", str(tmp_path / "w"), "--no-upload"])
    assert rc == 2


def test_resume_tokenizer_reuse_selection():
    assert select_tokenizer_mode(stream_corpus=True, has_resume_tokenizer=True) == "resume"
    assert select_tokenizer_mode(stream_corpus=True, has_resume_tokenizer=False) == "pinned"
    assert select_tokenizer_mode(stream_corpus=False, has_resume_tokenizer=True) == "resume"
    assert select_tokenizer_mode(stream_corpus=False, has_resume_tokenizer=False) == "train"


def test_effective_offset_resume_cursor_and_mismatch():
    meta = {"training": {"corpus_source": "finemath-4plus", "corpus_cursor_records": 1234,
                         "corpus_bytes_kept": 999}}
    # Offset 0 + resume continues at the checkpoint cursor (chaining default).
    assert effective_corpus_offset(requested_offset=0, resume_meta=meta, corpus_source="finemath-4plus") == 1234
    # Explicit positive offset wins (operator rewind/ffwd).
    assert effective_corpus_offset(requested_offset=10, resume_meta=meta, corpus_source="finemath-4plus") == 10
    # Fresh run: requested offset only.
    assert effective_corpus_offset(requested_offset=7, resume_meta=None, corpus_source="finemath-4plus") == 7
    assert effective_corpus_offset(requested_offset=0, resume_meta=None, corpus_source="finemath-4plus") == 0
    # Mixing sources / repo checkpoint -> streaming resume refuses.
    with pytest.raises(ValueError, match="refusing to mix corpora"):
        effective_corpus_offset(requested_offset=0, resume_meta=meta, corpus_source="smollm-cosmopedia-v2")
    repo_meta = {"training": {"steps": 60}}
    with pytest.raises(ValueError, match="refusing to mix corpora"):
        effective_corpus_offset(requested_offset=0, resume_meta=repo_meta, corpus_source="finemath-4plus")


def test_pinned_tokenizer_resolution_local_and_fake_hf(tmp_path):
    release = tmp_path / "soren-bpe-32768-tok-test"
    release.mkdir()
    (release / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert resolve_pinned_tokenizer_path(str(release)) == release / "tokenizer.json"
    assert resolve_pinned_tokenizer_path(str(release / "tokenizer.json")) == release / "tokenizer.json"

    captured = {}

    def fake_downloader(repo, filename):
        captured["repo"], captured["filename"] = repo, filename
        return release / "tokenizer.json"

    got = resolve_pinned_tokenizer_path(
        "soren-bpe-32768-tok-test", upload_repo="eliosmernica15/soren-models", downloader=fake_downloader
    )
    assert got == release / "tokenizer.json"
    assert captured == {"repo": "eliosmernica15/soren-models",
                        "filename": "soren-bpe-32768-tok-test/tokenizer.json"}

    def failing_downloader(repo, filename, repo_type="model"):
        raise RuntimeError("404")

    with pytest.raises(ValueError, match="cannot resolve pinned tokenizer"):
        resolve_pinned_tokenizer_path("missing/release", downloader=failing_downloader)
    with pytest.raises(ValueError, match="--tokenizer-path is required"):
        resolve_pinned_tokenizer_path("")


def test_periodic_checkpointer_writes_complete_resumable_set(tmp_path):
    """A periodic save must contain weights+optimizer+manifest, not just optimizer.pt."""
    import json as _json

    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers

    from ml.models.loader import load_any_checkpoint
    from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
    from scripts.free_remote_train import PeriodicCheckpointer

    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "hello": 3, "world": 4}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    cfg = Veyra007Config(
        architecture_version="veyra-007", vocab_size=5, context_length=16,
        embed_dim=32, num_layers=1, num_heads=4, num_kv_heads=2,
        intermediate_dim=64, tie_word_embeddings=True, mtp_num_heads=0,
    )
    torch.manual_seed(7)
    model = Veyra007ForCausalLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    checkpointer = PeriodicCheckpointer(
        tmp_path / "work", upload_repo="owner/repo", upload_enabled=False
    )
    metadata = checkpointer.build_metadata(
        cfg,
        actual_vocab=5,
        tokenizer_sha256="0" * 64,
        corpus_fields={"corpus_source": "finemath-4plus", "corpus_cursor_records": 42},
        training={"steps": 123, "periodic_checkpoint": True},
    )
    checkpointer.save_and_upload(
        model,
        opt,
        metadata,
        tok_path,
        '{"tokenizer_class":"PreTrainedTokenizerFast"}',
        notice_text="notice",
        history={"cumulative_steps": 123, "losses": [1.0]},
    )

    out = tmp_path / "work" / "soren-125m-v0.1"
    for name in (
        "model.safetensors", "metadata.json", "tokenizer.json",
        "tokenizer_config.json", "optimizer.pt", "training_history.json",
        "manifest.json", "NOTICE",
    ):
        assert (out / name).is_file(), name
    manifest = _json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "optimizer.pt" in manifest["files"]
    # The bootstrap manifest must not contain a self-entry: its own hash
    # would change when written, making every resume fail verification.
    assert "manifest.json" not in manifest["files"]
    loaded, state, loaded_cfg = load_any_checkpoint(out, device="cpu")
    assert loaded_cfg.vocab_size == 5
    assert state["training"]["steps"] == 123

    # Regression (TRAIN5K 52096582911): after a periodic save, the final save
    # in the same directory must overwrite cleanly instead of raising
    # FileExistsError and discarding the completed run.
    final_metadata = checkpointer.build_metadata(
        cfg,
        actual_vocab=5,
        tokenizer_sha256="0" * 64,
        corpus_fields={"corpus_source": "finemath-4plus", "corpus_cursor_records": 43},
        training={"steps": 124, "periodic_checkpoint": False},
    )
    checkpointer.save_and_upload(
        model,
        opt,
        final_metadata,
        tok_path,
        '{"tokenizer_class":"PreTrainedTokenizerFast"}',
        notice_text="notice-final",
        history={"cumulative_steps": 124, "losses": [1.0, 0.5]},
    )
    loaded, state, loaded_cfg = load_any_checkpoint(out, device="cpu")
    assert state["training"]["steps"] == 124
    assert (out / "NOTICE").read_text(encoding="utf-8") == "notice-final"


def test_notice_generation_odcby(tmp_path):
    source = get_source("finemath-4plus")
    notice = build_notice(source, license_review_ref="review-2026-12-27-finemath",
                          cursor_records=42, bytes_kept=12345)
    for needle in (source.key, source.hf_dataset_id, source.revision, "ODC-By",
                   "review-2026-12-27-finemath", "corpus_cursor_records"):
        assert needle in notice, needle
    assert "ODC-By 1.0 attribution" in source_attribution(source, "review-x")
    assert "attribution" in source_attribution(source).lower()

    written = write_notice_files(tmp_path / "ckpt", notice)
    names = sorted(p.name for p in written)
    assert names == ["NOTICE", "data-attribution.txt"]
    for p in written:
        assert p.read_text(encoding="utf-8") == notice


def test_metadata_cursor_fields():
    source = get_source("smollm-cosmopedia-v2")
    sha = "ab" * 32
    fields = corpus_metadata_fields(
        source, license_review_ref="review-1", cursor_records=777,
        bytes_kept_this_run=1000, prior_bytes_kept=250, actual_vocab=32768, tokenizer_sha256=sha,
    )
    assert fields["corpus_source"] == "smollm-cosmopedia-v2"
    assert fields["hf_dataset_id"] == source.hf_dataset_id
    assert fields["revision"] == source.revision
    assert fields["license"] == source.license == "ODC-By-1.0"
    assert fields["license_review_ref"] == "review-1"
    assert fields["corpus_cursor_records"] == 777
    assert fields["corpus_bytes_kept"] == 1250  # cumulative across chained runs
    assert fields["corpus_bytes_kept_this_run"] == 1000
    assert fields["actual_vocab"] == 32768
    assert fields["tokenizer_sha256"] == sha
    assert source.hf_dataset_id in fields["attribution"]
    assert "ODC-By" in fields["attribution"]


def test_dispatch_command_corpus_passthrough_and_backward_compat():
    legacy = dispatch_command(steps=240, seq_len=128, vocab_size=4096,
                              resume_from="soren-125m-v0.1", target_steps=300, save_interval=60)
    assert "steps=240" in legacy
    assert not any(c.startswith("corpus_source=") for c in legacy)

    cmd = dispatch_command(
        steps=300, seq_len=256, vocab_size=32768, resume_from="soren-125m-v0.1",
        target_steps=600, save_interval=60, corpus_source="finemath-4plus",
        corpus_max_mb="50", corpus_offset="1234", tokenizer_path="soren-bpe-32768-x",
        license_review_ref="review-2026-12-27-finemath", out_subdir="soren-smollm-v0.1",
    )
    for needle in ("corpus_source=finemath-4plus", "corpus_max_mb=50", "corpus_offset=1234",
                   "tokenizer_path=soren-bpe-32768-x", "license_review_ref=review-2026-12-27-finemath",
                   "resume_from=soren-125m-v0.1", "out_subdir=soren-smollm-v0.1"):
        assert needle in cmd, needle


def test_workflow_wires_corpus_flags_conditionally():
    from pathlib import Path

    text = Path(".github/workflows/free-remote-train.yml").read_text(encoding="utf-8")
    for needle in ("corpus_source:", "corpus_max_mb:", "corpus_offset:", "tokenizer_path:",
                   "license_review_ref:", "timeout-minutes: 330",
                   "SOREN_LICENSE_REVIEW_REF", "--stream-corpus", "--corpus-source",
                   'if [ -n "$INPUT_CORPUS_SOURCE" ]', "datasets",
                   "secrets.HF_TOKEN"):
        assert needle in text, needle
