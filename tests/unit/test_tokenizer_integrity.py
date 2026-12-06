from ml.tokenizer.artifacts import DEFAULT_VALIDATION_SAMPLES
from ml.tokenizer.train_tokenizer import load_tokenizer, save_tokenizer, train_tokenizer


def test_generated_tokenizer_round_trips_supported_text_before_and_after_save(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "Veyra tokenizer corpus with English, punctuation, and Unicode: "
        "café Καλημέρα 世界 مرحبا שלום 🙂\n"
        "def greet(name): return f'Hello, {name}!'\n"
        "URL https://example.test/a?b=1\n" * 20,
        encoding="utf-8",
    )
    tokenizer = train_tokenizer(corpus, vocab_size=512)
    sample_texts = DEFAULT_VALIDATION_SAMPLES

    for text in sample_texts:
        first = tokenizer.encode(text, add_special_tokens=False)
        second = tokenizer.encode(text, add_special_tokens=False)
        assert first.ids == second.ids
        assert all(0 <= token_id < tokenizer.get_vocab_size() for token_id in first.ids)
        assert tokenizer.decode(first.ids, skip_special_tokens=False) == text

    special_ids = [tokenizer.token_to_id(token) for token in ("</s>", "<pad>", "<unk>")]
    assert all(token_id is not None for token_id in special_ids)
    assert len(set(special_ids)) == len(special_ids)

    output = tmp_path / "tokenizer.json"
    save_tokenizer(tokenizer, output)
    loaded = load_tokenizer(output)
    assert loaded.get_vocab_size() == tokenizer.get_vocab_size()
    assert [loaded.token_to_id(token) for token in ("</s>", "<pad>", "<unk>")] == special_ids
    for text in sample_texts:
        encoded = loaded.encode(text, add_special_tokens=False)
        assert encoded.ids == tokenizer.encode(text, add_special_tokens=False).ids
        assert loaded.decode(encoded.ids, skip_special_tokens=False) == text
