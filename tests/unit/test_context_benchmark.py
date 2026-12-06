from types import SimpleNamespace

import pytest
import torch

from scripts.benchmark_context import make_input_ids, run_benchmarks


class _Tokenizer:
    def encode(self, _text, add_special_tokens=False):
        assert add_special_tokens is False
        return SimpleNamespace(ids=[3, 5, 7])


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(context_length=4)

    def forward(self, tokens):
        return torch.zeros((tokens.shape[0], tokens.shape[1], 2), device=tokens.device)


def test_context_benchmark_builds_exact_lengths_and_records_processed_tokens():
    tokenizer = _Tokenizer()
    model = _Model()

    assert make_input_ids(tokenizer, 5) == [3, 5, 7, 3, 5]
    results = run_benchmarks(model, tokenizer, [2, 4], max_tokens=4)

    assert [result["input_tokens"] for result in results] == [2, 4]
    assert [result["processed_tokens"] for result in results] == [2, 4]
    assert all(result["peak_cuda_memory_bytes"] is None for result in results)


def test_context_benchmark_rejects_context_or_safety_cap_overflow():
    model = _Model()
    tokenizer = _Tokenizer()

    with pytest.raises(ValueError, match="exceeds checkpoint context"):
        run_benchmarks(model, tokenizer, [5], max_tokens=8)
    with pytest.raises(ValueError, match="exceeds safety cap"):
        run_benchmarks(model, tokenizer, [4], max_tokens=3)
