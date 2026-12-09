"""Offline HF integration using random test-only weights, never a quality test."""
import pytest


def test_real_hf_runtime_with_random_tiny_safetensors(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    pytest.importorskip("safetensors")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from ml.foundation.hf_loader import HuggingFaceBackend
    from ml.hardware import inspector

    monkeypatch.setattr(inspector, "_mem_available_bytes", lambda: 1_000_000_000)
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "hello": 3, "there": 4, "again": 5}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    wrapped = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                                                   pad_token="[PAD]", eos_token="[EOS]")
    wrapped.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
    wrapped.save_pretrained(tmp_path)
    config = transformers.GPT2Config(vocab_size=len(vocab), n_positions=64, n_ctx=64,
                                     n_embd=16, n_layer=1, n_head=2, eos_token_id=2, pad_token_id=0)
    transformers.GPT2LMHeadModel(config).save_pretrained(tmp_path, safe_serialization=True)
    backend = HuggingFaceBackend(str(tmp_path), source_model_id="synthetic/random-test-only",
                                 revision="a" * 40, device_map="cpu")
    first = backend.generate_chat([{"role": "user", "content": "hello"},
                                   {"role": "assistant", "content": "there"},
                                   {"role": "user", "content": "again"}], max_new_tokens=3, temperature=0)
    second = backend.generate_chat([{"role": "user", "content": "hello"},
                                    {"role": "assistant", "content": "there"},
                                    {"role": "user", "content": "again"}], max_new_tokens=3, temperature=0)
    assert first["output"] == second["output"]
    assert first["chat_template_used"] and first["context_tokens"] == 3
    assert first["generated_tokens"] >= 1 and first["artifact_sha256"]["model.safetensors"]
    assert first["model_id"] == "synthetic/random-test-only"
    backend.unload()
    assert not backend.loaded


def test_synthetic_qwen3_safetensors_chat_template_and_reload(tmp_path, monkeypatch):
    """Random tiny Qwen3 architecture fixture; not genuine pretrained inference."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    pytest.importorskip("safetensors")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from ml.foundation.hf_loader import HuggingFaceBackend
    from ml.hardware import inspector

    monkeypatch.setattr(inspector, "_mem_available_bytes", lambda: 1_000_000_000)
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "hello": 3, "there": 4,
             "again": 5, "think": 6, "plain": 7}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    wrapped = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]",
                                                   pad_token="[PAD]", eos_token="[EOS]")
    wrapped.chat_template = ("{% for message in messages %}{{ message['content'] }} {% endfor %}"
                             "{% if enable_thinking %}think{% else %}plain{% endif %}")
    wrapped.save_pretrained(tmp_path)
    cfg = transformers.Qwen3Config(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                                   num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                   head_dim=8, max_position_embeddings=32, eos_token_id=2, pad_token_id=0)
    transformers.Qwen3ForCausalLM(cfg).save_pretrained(tmp_path, safe_serialization=True)
    backend = HuggingFaceBackend(str(tmp_path), source_model_id="synthetic/qwen3-random-test-only",
                                 revision="a" * 40, device_map="cpu")
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "there"},
                {"role": "user", "content": "again"}]
    plain = backend.generate_chat(messages, max_new_tokens=3, temperature=0, enable_thinking=False)
    repeat = backend.generate_chat(messages, max_new_tokens=3, temperature=0, enable_thinking=False)
    assert plain["output"] == repeat["output"] and plain["context_tokens"] == 4
    assert backend._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=True).endswith("think")
    assert backend._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False).endswith("plain")
    with pytest.raises(ValueError, match="context"):
        backend.generate_chat(messages, max_new_tokens=29, enable_thinking=False)
    old_hash = plain["artifact_sha256"]
    backend.unload()
    assert not backend.loaded
    again = backend.generate_chat(messages, max_new_tokens=3, temperature=0, enable_thinking=False)
    assert again["output"] == plain["output"] and again["artifact_sha256"] == old_hash
    backend.unload()
