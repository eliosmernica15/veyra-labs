#!/usr/bin/env python3
"""Parameter-efficient LoRA for VeyraPrimeV2 (and legacy VeyraPrime linears).

Implements LoRA (Hu et al.) directly on ``nn.Linear`` modules: frozen base
weights, trainable low-rank deltas (A: k×r, B: r×d, scaling α/r), exact
merge-back. Targeting the attention projections of the v2 blocks by
default. This is the $0-CPU-viable fine-tuning path for small native
models; for large third-party foundations use HF PEFT (see
``ml/foundation/hf_loader.py`` notes) — same math, framework-provided.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.empty(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.merged:
            out = out + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return out

    def merge(self) -> None:
        if not self.merged:
            self.base.weight.data += (self.lora_B @ self.lora_A) * self.scaling
            self.merged = True

    def unmerge(self) -> None:
        if self.merged:
            self.base.weight.data -= (self.lora_B @ self.lora_A) * self.scaling
            self.merged = False

    def trainable_parameters(self) -> int:
        return int(self.lora_A.numel() + self.lora_B.numel())


_TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "qkv", "proj")


def apply_lora(model: nn.Module, *, rank: int = 8, alpha: float = 16.0,
               targets: Optional[Iterable[str]] = None) -> List[LoRALinear]:
    """Replace target Linear modules in-place; freeze everything else."""
    suffixes = tuple(targets) if targets else _TARGET_SUFFIXES
    # Freeze all base params first; LoRA params are the only trainables.
    for p in model.parameters():
        p.requires_grad_(False)
    replaced: List[LoRALinear] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in suffixes \
                    and not isinstance(child, LoRALinear):
                lora = LoRALinear(child, rank=rank, alpha=alpha)
                setattr(module, child_name, lora)
                replaced.append(lora)
    if not replaced:
        raise ValueError(f"no Linear modules matched targets {suffixes}")
    return replaced


def lora_parameters(model: nn.Module):
    return [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]


def merge_lora(model: nn.Module) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
            count += 1
    return count


def lora_summary(model: nn.Module) -> dict:
    layers = [m for m in model.modules() if isinstance(m, LoRALinear)]
    total = sum(m.trainable_parameters() for m in layers)
    full = sum(p.numel() for p in model.parameters())
    return {"lora_layers": len(layers), "trainable_params": total, "total_params": full,
            "trainable_ratio": round(total / max(1, full), 6)}
