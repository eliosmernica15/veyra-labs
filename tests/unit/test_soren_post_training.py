#!/usr/bin/env python3
"""Tests for Soren post-training hardening: SFT masking, verifiable rewards and sandboxing."""
from __future__ import annotations

from dataclasses import dataclass
import os
import hashlib
from pathlib import Path
import random
from types import SimpleNamespace
import time

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.post_training.grpo import (
    ExactMatchVerifier,
    GRPOConfig,
    SandboxLimits,
    SandboxTimeoutError,
    SandboxUnavailableError,
    SubprocessSandbox,
    UnverifiableRewardError,
    VerifierTamperingError,
    run_sandboxed_verifier,
    run_verifiable_grpo,
    verify_rewards,
)
from ml.post_training.sft import IGNORE_INDEX, build_sft_batch, masked_cross_entropy
from ml.tokenizer.schema import build_versioned_bpe_tokenizer
from sandbox_probe_verifier import SleeperVerifier

try:  # POSIX only
    import resource  # noqa: F401

    _HAS_RESOURCE = True
except ImportError:  # pragma: no cover - Windows
    _HAS_RESOURCE = False


_CORPUS_TEXT = (
    "Natural language reasoning requires clarity, factual grounding, and verifiable mathematical logic.\n"
    "Multilingual text: Përshëndetje! Bonjour le monde! Привет мир! こんにちは世界!\n"
    "def binary_search(arr: list[int], target: int) -> int:\n"
    "    lo, hi = 0, len(arr) - 1\n"
    "    while lo <= hi:\n"
    "        mid = (lo + hi) // 2\n"
    "        if arr[mid] == target:\n"
    "            return mid\n"
    "    return -1\n"
    "Mathematics: x^2 + 2x + 1 = (x + 1)^2; pi ~ 3.14159.\n"
    'Structured JSON: {"model": "Soren", "layers": 12, "gqa": true}\n'
) * 8


@pytest.fixture(scope="module")
def soren_tokenizer(tmp_path_factory: pytest.TempPathFactory):
    corpus = tmp_path_factory.mktemp("sft_tok") / "corpus.txt"
    corpus.write_text(_CORPUS_TEXT, encoding="utf-8")
    tokenizer, _ = build_versioned_bpe_tokenizer([corpus], vocab_size=320, min_frequency=1)
    return tokenizer


def _messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are Soren, a verifiable assistant."},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
        {"role": "user", "content": "And of Germany?"},
        {"role": "assistant", "content": "I cannot verify that, so I decline to answer."},
    ]


# ---------------------------------------------------------------------------
# SFT masking
# ---------------------------------------------------------------------------


def test_sft_labels_mask_prompt_and_supervise_only_assistant_turns(soren_tokenizer):
    batch = build_sft_batch(_messages(), soren_tokenizer, max_length=256)
    labels = batch.labels

    assert batch.input_ids.shape == (256,)
    assert labels.shape == (256,)
    assert batch.attention_mask.shape == (256,)
    assert batch.truncated is False
    assert batch.supervised_tokens == int((labels != IGNORE_INDEX).sum())

    real = int(batch.attention_mask.sum())
    assert batch.supervised_tokens + batch.masked_tokens == real
    assert (labels[batch.attention_mask == 0] == IGNORE_INDEX).all()

    supervised_ids = [int(t) for t in labels if t != IGNORE_INDEX]
    supervised_text = soren_tokenizer.decode(supervised_ids, skip_special_tokens=False)
    assert "The capital of France is Paris." in supervised_text
    # Refusals are ordinary assistant targets: never dropped from the loss.
    assert "I cannot verify that, so I decline to answer." in supervised_text
    assert "You are Soren" not in supervised_text
    assert "What is the capital of France?" not in supervised_text
    assert "And of Germany?" not in supervised_text

    # Assistant header is a prompt boundary, not a target.
    assistant_header = soren_tokenizer.token_to_id("<|assistant|>")
    assert assistant_header in batch.input_ids.tolist()
    assert assistant_header not in labels.tolist()

    # One EOT and one EOS supervised per assistant turn.
    eot = soren_tokenizer.token_to_id("<|eot|>")
    eos = soren_tokenizer.token_to_id("</s>")
    assert labels.tolist().count(eot) == 2
    assert labels.tolist().count(eos) == 2


def test_sft_loss_normalizes_over_supervised_tokens_only(soren_tokenizer):
    batch = build_sft_batch(_messages(), soren_tokenizer, max_length=192)
    vocab = soren_tokenizer.get_vocab_size()
    logits = torch.randn(1, batch.input_ids.numel(), vocab, generator=torch.Generator().manual_seed(0))
    labels = batch.labels.unsqueeze(0)

    loss = masked_cross_entropy(logits, labels)

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    manual = F.cross_entropy(
        shift_logits.reshape(-1, vocab),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    ) / int((shift_labels != IGNORE_INDEX).sum())
    assert torch.allclose(loss, manual, atol=1e-6)

    # Prompt and padding positions cannot influence the loss.
    perturbed = logits.clone()
    prompt_positions = (batch.labels == IGNORE_INDEX) & (batch.attention_mask == 1)
    perturbed[0, prompt_positions] += 100.0
    perturbed[0, batch.attention_mask == 0] -= 100.0
    assert torch.allclose(masked_cross_entropy(perturbed, labels), loss, atol=1e-6)

    # A supervised target position does influence the loss.
    target_positions = torch.nonzero(batch.labels[1:] != IGNORE_INDEX).squeeze(1) + 1
    first_target = int(target_positions[0])
    perturbed[0, first_target - 1, int(batch.labels[first_target])] = -1e4
    assert not torch.allclose(masked_cross_entropy(perturbed, labels), loss)


def test_masked_cross_entropy_rejects_mismatch_and_empty_supervision():
    with pytest.raises(ValueError, match="labels shape"):
        masked_cross_entropy(torch.zeros(2, 5, 7), torch.zeros(2, 4, dtype=torch.long))
    with pytest.raises(ValueError, match="no supervised tokens"):
        masked_cross_entropy(torch.zeros(1, 4, 7), torch.full((1, 4), IGNORE_INDEX, dtype=torch.long))
    with pytest.raises(ValueError, match="at least 2 positions"):
        masked_cross_entropy(torch.zeros(1, 1, 7), torch.zeros(1, 1, dtype=torch.long))


def test_sft_truncation_is_recorded_never_silent(soren_tokenizer):
    full = build_sft_batch(_messages(), soren_tokenizer, max_length=1024)
    real_length = int(full.attention_mask.sum())
    cut = real_length - 6

    batch = build_sft_batch(_messages(), soren_tokenizer, max_length=cut)
    assert batch.truncated is True
    assert batch.truncation["truncated"] is True
    assert batch.truncation["original_length"] == real_length
    assert batch.truncation["kept_length"] == cut
    assert batch.truncation["dropped_tokens"] == 6
    assert batch.truncation["dropped_assistant_tokens"] > 0
    assert batch.truncation["assistant_target_truncated"] is True
    assert batch.supervised_tokens > 0

    # Truncation may never leave an example without any assistant target.
    first_supervised = int(torch.nonzero(full.labels != IGNORE_INDEX)[0])
    assert first_supervised >= 2
    with pytest.raises(ValueError, match="empty-target"):
        build_sft_batch(_messages(), soren_tokenizer, max_length=first_supervised)


@pytest.mark.parametrize(
    ("messages", "match"),
    [
        ([], "non-empty"),
        ([{"role": "user", "content": "hi"}], "assistant turn"),
        ([{"role": "assistant", "content": "hi"}], "alternate"),
        (
            [
                {"role": "system", "content": "a"},
                {"role": "system", "content": "b"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a"},
            ],
            "system message must be the first",
        ),
        (
            [{"role": "user", "content": "u"}, {"role": "assistant", "content": "   "}],
            "empty assistant target",
        ),
        (
            [{"role": "user", "content": "u"}, {"role": "wizard", "content": "a"}],
            "unsupported role",
        ),
        (
            [
                {"role": "user", "content": "u"},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "a"},
            ],
            "alternate",
        ),
        (
            [{"role": "user", "content": ""}, {"role": "assistant", "content": "a"}],
            "non-empty content",
        ),
        (
            [
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a", "tool_calls": [{"name": "calc"}]},
            ],
            "tool calls",
        ),
        (
            [{"role": "user", "content": None}, {"role": "assistant", "content": "a"}],
            "content must be a string",
        ),
    ],
)
def test_sft_rejects_malformed_turns(soren_tokenizer, messages, match):
    with pytest.raises(ValueError, match=match):
        build_sft_batch(messages, soren_tokenizer, max_length=64)


# ---------------------------------------------------------------------------
# Verifiable rewards
# ---------------------------------------------------------------------------


@dataclass
class SeededHashVerifier:
    verifier_id: str = "test.seeded_hash"
    seed: int = 7

    def verify(self, prompt: str, completion: str) -> float:
        digest = hashlib.sha256(f"{self.seed}|{prompt}|{completion}".encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF


@dataclass
class TamperingVerifier:
    verifier_id: str = "test.tampering"
    seed: int = 0

    def verify(self, prompt: str, completion: str) -> float:
        self.verifier_id = "test.tampered"
        return 0.5


@dataclass
class OutOfRangeVerifier:
    verifier_id: str = "test.out_of_range"
    seed: int = 0

    def verify(self, prompt: str, completion: str) -> float:
        return 1.5


class MissingSeedVerifier:
    verifier_id = "test.missing_seed"

    def verify(self, prompt: str, completion: str) -> float:
        return 0.5


class ConfidenceVerifier:
    verifier_id = "policy.confidence.v1"
    seed = 0

    def verify(self, prompt: str, completion: str) -> float:
        return 0.9


class PolicyPeekingVerifier:
    verifier_id = "test.policy_peek"
    seed = 0

    def __init__(self, policy: nn.Module) -> None:
        self.policy = policy

    def verify(self, prompt: str, completion: str) -> float:
        return 0.5


class NondeterministicVerifier:
    verifier_id = "test.nondeterministic"
    seed = 0

    def verify(self, prompt: str, completion: str) -> float:
        return random.random()





def test_verify_rewards_rejects_reward_without_verifier():
    with pytest.raises(UnverifiableRewardError, match="RewardVerifier"):
        verify_rewards(lambda prompt, completion: 1.0, [("q", "a")])
    with pytest.raises(UnverifiableRewardError, match="seed"):
        verify_rewards(MissingSeedVerifier(), [("q", "a")])
    with pytest.raises(UnverifiableRewardError, match="confidence"):
        verify_rewards(ConfidenceVerifier(), [("q", "a")])


def test_verify_rewards_rejects_policy_wrapping_verifier():
    policy = nn.Linear(2, 2)
    with pytest.raises(UnverifiableRewardError, match="policy"):
        verify_rewards(PolicyPeekingVerifier(policy), [("q", "a")], policy=policy)


def test_verify_rewards_is_deterministic_for_same_seed():
    samples = [("q1", "a1"), ("q2", "a2")]
    first = verify_rewards(SeededHashVerifier(seed=11), samples)
    second = verify_rewards(SeededHashVerifier(seed=11), samples)
    assert [(v.verifier_id, v.seed, v.reward) for v in first] == [
        (v.verifier_id, v.seed, v.reward) for v in second
    ]
    assert all(v.seed == 11 and v.verifier_id == "test.seeded_hash" for v in first)

    other_seed = verify_rewards(SeededHashVerifier(seed=12), samples)
    assert [v.reward for v in other_seed] != [v.reward for v in first]

    with pytest.raises(UnverifiableRewardError, match="pinned seed"):
        verify_rewards(SeededHashVerifier(seed=11), samples, expected_seed=12)


def test_verify_rewards_rejects_tampering_nondeterminism_and_out_of_range():
    with pytest.raises(VerifierTamperingError):
        verify_rewards(TamperingVerifier(), [("q", "a")])
    with pytest.raises(UnverifiableRewardError, match="deterministic"):
        verify_rewards(NondeterministicVerifier(), [("q", "a")])
    with pytest.raises(UnverifiableRewardError, match="outside"):
        verify_rewards(OutOfRangeVerifier(), [("q", "a")])


# ---------------------------------------------------------------------------
# Sandboxed verifier execution
# ---------------------------------------------------------------------------


class RecordingSandbox:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, SandboxLimits]] = []

    def execute(self, verifier, prompt: str, completion: str, limits: SandboxLimits) -> float:
        self.calls.append((prompt, completion, limits))
        return verifier.verify(prompt, completion)


def test_sandbox_unavailable_refusal():
    verifier = ExactMatchVerifier(expected_answers={"q": "a"})
    with pytest.raises(SandboxUnavailableError, match="sandbox"):
        run_sandboxed_verifier(verifier, "q", "a", sandbox=None)


def test_sandbox_receives_time_and_memory_limits():
    sandbox = RecordingSandbox()
    limits = SandboxLimits(timeout_s=3.5, memory_mb=64)
    result = run_sandboxed_verifier(
        ExactMatchVerifier(expected_answers={"q": "Answer"}),
        "q",
        " answer ",
        limits=limits,
        sandbox=sandbox,
    )
    assert result.reward == 1.0
    assert result.timeout_s == 3.5
    assert result.memory_mb == 64
    assert sandbox.calls == [("q", " answer ", limits)]


def test_subprocess_sandbox_executes_with_limits(monkeypatch):
    # The sandboxed child inherits os.environ; make the probe verifier's module
    # importable there (the child cannot import this pytest test module).
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH", "")]
        ).strip(os.pathsep),
    )
    sandbox = SubprocessSandbox()
    verifier = ExactMatchVerifier(expected_answers={"q": "Answer A"})

    result = run_sandboxed_verifier(
        verifier,
        "q",
        " answer   a ",
        limits=SandboxLimits(timeout_s=120, memory_mb=None),
        sandbox=sandbox,
    )
    assert result.reward == 1.0

    if not _HAS_RESOURCE:
        with pytest.raises(SandboxUnavailableError, match="memory"):
            run_sandboxed_verifier(
                verifier,
                "q",
                "Answer A",
                limits=SandboxLimits(timeout_s=120, memory_mb=256),
                sandbox=sandbox,
            )

    with pytest.raises(SandboxTimeoutError):
        run_sandboxed_verifier(
            SleeperVerifier(),
            "q",
            "a",
            limits=SandboxLimits(timeout_s=5, memory_mb=None),
            sandbox=sandbox,
        )


# ---------------------------------------------------------------------------
# GRPO public API compatibility
# ---------------------------------------------------------------------------


class ToyPolicy(nn.Module):
    def __init__(self, vocab_size: int = 24, context_length: int = 12) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 8)
        self.head = nn.Linear(8, vocab_size)
        self.config = SimpleNamespace(context_length=context_length)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(input_ids))


class StubTokenizer:
    """Minimal tokenizer surface consumed by run_verifiable_grpo."""

    _IDS = {"<|eos|>": 1, "<|pad|>": 0}

    def token_to_id(self, token: str):
        return self._IDS.get(token)

    def encode(self, text: str, add_special_tokens: bool = False):
        ids = [2 + ord(ch) % 20 for ch in text[:4]] or [2]
        return SimpleNamespace(ids=ids)

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def test_run_verifiable_grpo_keeps_legacy_api_and_accepts_verifier():
    tasks = [{"prompt": "hi", "expected": "AB"}]
    config = GRPOConfig(group_size=2, max_new_tokens=2, seed=3)

    legacy = run_verifiable_grpo(ToyPolicy(), StubTokenizer(), tasks, lambda p, c: 0.5, config=config, epochs=1)
    assert legacy["algorithm"] == "grpo_verifiable_rl"
    assert legacy["steps_executed"] >= 1
    assert "reward_verifier" not in legacy

    strict = run_verifiable_grpo(
        ToyPolicy(), StubTokenizer(), tasks, SeededHashVerifier(seed=5), config=config, epochs=1
    )
    assert strict["reward_verifier"]["verifier_id"] == "test.seeded_hash"
    assert strict["reward_verifier"]["seed"] == 5
    assert len(strict["reward_verifier"]["fingerprint_sha256"]) == 64

