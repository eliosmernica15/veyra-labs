#!/usr/bin/env python3
"""Soren - Veyra Labs' native Veyra-007-derived open model family.

Soren is a first-party Veyra Labs architecture built directly on the native
``Veyra007ForCausalLM`` decoder (``architecture_version="veyra-007"``):
QK-RMSNorm grouped-query attention, NTK-aware RoPE, SwiGLU feed-forward blocks
and Multi-Token Prediction (MTP) lookahead heads. It is a native
Veyra-007-derived architecture, **not** a third-party model, wrapper, or
re-export of any external checkpoint.

Released sizes:
- ``SOREN_125M`` - fully specified here (``build_soren_125m``).
- ``SOREN_3B`` - sizing specification only (``SOREN_3B_CONFIG``); this module
  never allocates the 3B weights.

Release identifiers follow ``soren-<size>-v<version>`` (see ``soren_release_id``).
"""
from __future__ import annotations

from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM

SOREN_FAMILY_ID = "soren"


def _soren_125m_config() -> Veyra007Config:
    """Soren-125M architecture config: dense GQA + QK-Norm + 2 MTP heads, tied embeddings."""
    return Veyra007Config(
        architecture_version="veyra-007",
        vocab_size=32_768,
        context_length=2_048,
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        num_kv_heads=4,
        intermediate_dim=2_816,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_num_heads=2,
        mtp_loss_weight=0.25,
        num_shared_experts=0,
        num_routed_experts=0,
        num_experts_per_tok=2,
        hybrid_linear_attention=False,
    )


def soren_125m_config() -> Veyra007Config:
    """Return a fresh Soren-125M architecture config without allocating any weights."""
    return _soren_125m_config()


def build_soren_125m() -> tuple[Veyra007ForCausalLM, Veyra007Config]:
    """Instantiate Soren-125M and verify the config's parameter accounting against the real model.

    Returns:
        ``(model, config)`` with 124,278,528 unique trainable parameters.

    Raises:
        RuntimeError: if ``config.param_estimate()`` disagrees with
            ``model.num_parameters()`` (the config and the architecture drifted apart).
    """
    config = soren_125m_config()
    model = Veyra007ForCausalLM(config)
    estimated = config.param_estimate()
    actual = model.num_parameters()
    if estimated != actual:
        raise RuntimeError(
            f"Soren-125M parameter estimate mismatch: config.param_estimate()={estimated} "
            f"!= model.num_parameters()={actual}"
        )
    return model, config


# Sizing specification for Soren-3B. This is a pure config object: no weights are
# allocated (``Veyra007ForCausalLM`` is deliberately never instantiated here).
# Estimated parameters: 3,003,336,704 (active per token: 2,986,555,392).
SOREN_3B_CONFIG: Veyra007Config = Veyra007Config(
    architecture_version="veyra-007",
    vocab_size=32_768,
    context_length=8_192,
    embed_dim=2_048,
    num_layers=48,
    num_heads=16,
    num_kv_heads=4,
    intermediate_dim=8_192,
    qk_norm=True,
    tie_word_embeddings=True,
    mtp_num_heads=2,
    mtp_loss_weight=0.25,
    num_shared_experts=0,
    num_routed_experts=0,
    num_experts_per_tok=2,
    hybrid_linear_attention=False,
)


def soren_release_id(size: str, version: str) -> str:
    """Build a Soren release identifier, e.g. ``soren_release_id("125m", "0.1") == "soren-125m-v0.1"``.

    Args:
        size: Size tag such as ``"125m"`` or ``"3b"``.
        version: Semantic version, with or without a leading ``"v"``.
    """
    size_tag = size.strip().lower()
    version_tag = version.strip().lower().removeprefix("v")
    if not size_tag:
        raise ValueError("size must be non-empty")
    if not version_tag:
        raise ValueError("version must be non-empty")
    return f"{SOREN_FAMILY_ID}-{size_tag}-v{version_tag}"
