#!/usr/bin/env python3
"""Supervised fine-tuning (SFT) batch construction with exact assistant-only masking.

The masking contract matches the Soren chat template (``ml.tokenizer.schema``):

- prompt tokens (system / user turns, assistant headers) are masked with
  ``IGNORE_INDEX`` and never contribute to the loss;
- every assistant turn supervises its content *and* its ``<|eot|>`` / ``</s>``
  terminators, so the model learns when to stop;
- padding is masked in the labels and flagged in ``attention_mask``;
- truncation is always recorded in ``SFTBatch.truncation`` and a truncation
  that removes every assistant target token is rejected instead of silently
  producing an empty-target example.

``masked_cross_entropy`` normalizes over supervised tokens only, which makes
the loss independent of prompt length, padding and batch composition.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from ml.tokenizer.schema import SPECIAL_TOKENS, VeyraChatTemplate

IGNORE_INDEX = -1

_ALLOWED_ROLES = ("system", "user", "assistant")
_PROMPT_ONLY_ROLES = ("system", "user")


@dataclass(frozen=True)
class SFTBatch:
    """One padded, masked SFT training row.

    ``input_ids`` / ``labels`` / ``attention_mask`` are 1-D tensors of length
    ``max_length``. ``labels`` follow the Hugging Face convention: they are
    aligned with ``input_ids`` and ``masked_cross_entropy`` shifts them
    internally (label at position ``t`` is the target predicted from logits at
    position ``t - 1``).
    """

    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor
    supervised_tokens: int
    masked_tokens: int
    truncated: bool
    truncation: Dict[str, Any]


def _validate_chat(messages: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Validate a system/user/assistant conversation and reject malformed turns."""
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
        raise ValueError("messages must be a non-empty sequence of chat messages")

    expected_role = "user"
    seen_assistant = False
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError(f"message {index} must be a mapping with 'role' and 'content'")
        raw_role = message.get("role")
        if not isinstance(raw_role, str) or raw_role.strip().lower() not in _ALLOWED_ROLES:
            raise ValueError(
                f"message {index} has unsupported role {raw_role!r}; expected one of {_ALLOWED_ROLES}"
            )
        role = raw_role.strip().lower()
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(f"message {index} ({role}) content must be a string")
        if message.get("tool_calls"):
            raise ValueError(
                f"message {index}: tool calls belong to the tool-aware pipeline "
                "(ml.instruction_tuning.sft_pipeline), not build_sft_batch"
            )
        if role == "system":
            if index != 0:
                raise ValueError("system message must be the first message")
        else:
            if role != expected_role:
                raise ValueError(
                    f"message {index} has role {role!r} but {expected_role!r} was expected "
                    "(turns must alternate user/assistant after an optional system turn)"
                )
            expected_role = "assistant" if role == "user" else "user"
        if role in _PROMPT_ONLY_ROLES and not content.strip():
            raise ValueError(f"message {index} ({role}) must have non-empty content")
        if role == "assistant":
            if not content.strip():
                raise ValueError(f"message {index} is an empty assistant target; refusing to train on it")
            seen_assistant = True

    if not seen_assistant:
        raise ValueError("conversation must contain at least one assistant turn")
    if str(messages[-1].get("role", "")).strip().lower() != "assistant":
        raise ValueError("conversation must end with an assistant turn; a trailing prompt has no target")
    return list(messages)


def build_sft_batch(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: Tokenizer,
    max_length: int,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> SFTBatch:
    """Encode one chat conversation into a padded, assistant-only-supervised batch.

    Raises ``ValueError`` for malformed turns, empty assistant targets, a
    tokenizer without EOS/PAD tokens, or truncation that removes every
    assistant target token.
    """
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 2:
        raise ValueError("max_length must be an integer >= 2")
    if not isinstance(tokenizer, Tokenizer):
        raise TypeError("tokenizer must be a tokenizers.Tokenizer (the Soren versioned tokenizer)")
    validated = _validate_chat(messages)

    eos_id = tokenizer.token_to_id(SPECIAL_TOKENS.eos)
    eot_id = tokenizer.token_to_id(SPECIAL_TOKENS.eot)
    pad_id = tokenizer.token_to_id(SPECIAL_TOKENS.pad)
    if eos_id is None:
        raise ValueError(f"Tokenizer must define the EOS token {SPECIAL_TOKENS.eos!r}")
    if pad_id is None:
        raise ValueError(f"Tokenizer must define the PAD token {SPECIAL_TOKENS.pad!r}")

    template = VeyraChatTemplate()
    input_ids, labels = template.encode_supervised_conversation(
        tokenizer, validated, ignore_index=ignore_index
    )

    assistant_turns = sum(1 for m in validated if str(m.get("role", "")).strip().lower() == "assistant")
    supervised = [t for t in labels if t != ignore_index]
    if not supervised:
        raise ValueError("Encoded conversation has no supervised assistant tokens")
    if supervised.count(eos_id) < assistant_turns:
        raise ValueError(
            f"Every assistant turn must supervise its {SPECIAL_TOKENS.eos!r} terminator"
        )
    if eot_id is not None and supervised.count(eot_id) < assistant_turns:
        raise ValueError(
            f"Every assistant turn must supervise its {SPECIAL_TOKENS.eot!r} terminator"
        )

    original_length = len(input_ids)
    dropped_assistant = 0
    if original_length > max_length:
        dropped_assistant = sum(1 for t in labels[max_length:] if t != ignore_index)
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]
        if not any(t != ignore_index for t in labels):
            raise ValueError(
                f"max_length={max_length} truncates the conversation before any assistant target "
                "token; refusing to build an empty-target SFT example"
            )

    truncation: Dict[str, Any] = {
        "truncated": original_length > max_length,
        "original_length": original_length,
        "kept_length": min(original_length, max_length),
        "dropped_tokens": max(0, original_length - max_length),
        "dropped_assistant_tokens": dropped_assistant,
        "assistant_target_truncated": dropped_assistant > 0,
    }

    pad_length = max_length - len(input_ids)
    attention_mask = [1] * len(input_ids) + [0] * pad_length
    input_ids = input_ids + [pad_id] * pad_length
    labels = labels + [ignore_index] * pad_length

    return SFTBatch(
        input_ids=torch.tensor(input_ids, dtype=torch.long),
        labels=torch.tensor(labels, dtype=torch.long),
        attention_mask=torch.tensor(attention_mask, dtype=torch.long),
        supervised_tokens=sum(1 for t in labels if t != ignore_index),
        masked_tokens=sum(1 for t, m in zip(labels, attention_mask) if m == 1 and t == ignore_index),
        truncated=bool(truncation["truncated"]),
        truncation=truncation,
    )


def masked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Next-token cross entropy averaged over supervised tokens only.

    ``logits`` has shape ``(..., T, vocab)`` and ``labels`` shape ``(..., T)``
    aligned with the inputs (Hugging Face convention): the function shifts
    internally. Masked (prompt/padding) positions contribute neither to the
    numerator nor to the denominator.
    """
    if logits.dim() < 2:
        raise ValueError("logits must have at least 2 dimensions (..., T, vocab)")
    if labels.shape != logits.shape[:-1]:
        raise ValueError(
            f"labels shape {tuple(labels.shape)} must match logits shape {tuple(logits.shape)} without the vocab dimension"
        )
    if logits.size(-2) < 2:
        raise ValueError("at least 2 positions are required to form a next-token target")

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    supervised = shift_labels != ignore_index
    n_supervised = int(supervised.sum().item())
    if n_supervised == 0:
        raise ValueError("no supervised tokens in labels; refusing to return a zero loss")

    loss_sum = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )
    return loss_sum / n_supervised


__all__ = ["IGNORE_INDEX", "SFTBatch", "build_sft_batch", "masked_cross_entropy"]
