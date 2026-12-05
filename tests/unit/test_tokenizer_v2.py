from __future__ import annotations

import pytest

from ml.tokenizer.train_tokenizer import load_tokenizer, save_tokenizer, train_tokenizer


def test_training_uses_explicit_special_ids_and_round_trips_unicode_code(tmp_path):
    corpus = tmp_path / "corpus.txt"
    text = "def greet(name): return f'Hello, {name}!'\nΚαλημέρα 世界\n" * 20
    corpus.write_text(text, encoding="utf-8")

    tokenizer = train_tokenizer(corpus, vocab_size=128)
    encoded = tokenizer.encode("def greet(name): return f'Hello, {name}!'\nΚαλημέρα 世界")
    eos_id = tokenizer.token_to_id("</s>")

    assert eos_id is not None
    assert encoded.ids[-1] == eos_id
    assert tokenizer.token_to_id("<pad>") is not None
    assert tokenizer.token_to_id("<unk>") is not None
    assert tokenizer.decode(encoded.ids[:-1]) == "def greet(name): return f'Hello, {name}!'\nΚαλημέρα 世界"

    output = tmp_path / "tokenizer.json"
    save_tokenizer(tokenizer, output)
    assert load_tokenizer(output).token_to_id("</s>") == eos_id
    with pytest.raises(FileExistsError, match="overwrite"):
        save_tokenizer(tokenizer, output)


def test_training_rejects_missing_empty_and_invalid_corpora(tmp_path):
    missing = tmp_path / "missing.txt"
    empty = tmp_path / "empty.txt"
    empty.write_text(" \n", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        train_tokenizer(missing)
    with pytest.raises(ValueError, match="empty"):
        train_tokenizer(empty)
    with pytest.raises(ValueError, match="vocab_size"):
        train_tokenizer(empty, vocab_size=2)
