#!/usr/bin/env python3
"""Multi-turn, tool-aware Supervised Fine-Tuning (SFT) & Preference Optimization (DPO / ORPO).

Enforces:
- Strict response-only loss masking across multi-turn dialogues (`system`, `user`, `assistant`, `tool_call`, `tool_result`)
- Rejection of empty-target examples
- Automated EOS frequency tracking & EOS-collapse detection
- Pre- and post-tuning held-out validation loss + general-LM retention measurement
- Direct Preference Optimization (DPO, Rafailov et al., 2023) & Odds-Ratio Preference Optimization (ORPO, Hong et al., 2024)
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch.nn import functional as F
from torch.optim import AdamW
from tokenizers import Tokenizer

from ml.data.serialization import load_dataset, save_dataset
from ml.models.loader import load_any_checkpoint, save_safetensors_checkpoint
from ml.models.transformer import VeyraPrime
from ml.models.veyra005 import Veyra005ForCausalLM
from ml.path_utils import portable_path_string, resolve_portable_path
from ml.tokenizer.schema import SPECIAL_TOKENS, VeyraChatTemplate


IGNORE_INDEX = -1


def prepare_multiturn_sft_dataset(
    conversations: Sequence[Dict[str, Any]],
    tokenizer_path: Path,
    output_dir: Path,
    *,
    context_length: int = 256,
    seed: int = 42,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> Dict[str, Path]:
    """Encode multi-turn conversations with exact assistant-only loss masking and disjoint prompt-group splits."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite SFT dataset directory: {output_dir}")
    tok_file = resolve_portable_path(tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tok_file))
    tok_sha = hashlib.sha256(tok_file.read_bytes()).hexdigest()
    eos_id = tokenizer.token_to_id(SPECIAL_TOKENS.eos)
    pad_id = tokenizer.token_to_id(SPECIAL_TOKENS.pad)
    eot_id = tokenizer.token_to_id(SPECIAL_TOKENS.eot)
    if eos_id is None or pad_id is None:
        raise ValueError("Tokenizer must define </s> and <pad>")

    tpl = VeyraChatTemplate()
    grouped: Dict[str, List[Dict[str, Any]]] = {}

    for idx, conv in enumerate(conversations):
        if conv.get("rights_verified") is not True:
            raise ValueError(f"Conversation {idx} must declare rights_verified=True")
        messages = conv.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"Conversation {idx} must have at least 2 messages")
        first_user = next((str(m.get("content", "")) for m in messages if m.get("role") == "user"), f"conv-{idx}")
        group_key = " ".join(first_user.split()).casefold()
        grouped.setdefault(group_key, []).append(conv)

    if len(grouped) < 3:
        raise ValueError("At least 3 unique prompt groups are required for disjoint train/val/test SFT splits")

    groups = list(grouped.values())
    random.Random(seed).shuffle(groups)
    n_test = max(1, round(len(groups) * test_fraction))
    n_val = max(1, round(len(groups) * val_fraction))
    if n_test + n_val >= len(groups):
        n_test = 1
        n_val = 1

    split_groups = {
        "train": [c for g in groups[:len(groups) - n_val - n_test] for c in g],
        "val": [c for g in groups[len(groups) - n_val - n_test:len(groups) - n_test] for c in g],
        "test": [c for g in groups[len(groups) - n_test:] for c in g],
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    out_paths: Dict[str, Path] = {}
    special_non_content = {eos_id, pad_id}
    if eot_id is not None:
        special_non_content.add(eot_id)

    for split_name, split_convs in split_groups.items():
        samples: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for conv in split_convs:
            ids, labels = tpl.encode_supervised_conversation(tokenizer, conv["messages"], ignore_index=IGNORE_INDEX)
            if len(ids) < 2:
                raise ValueError("Encoded conversation too short")
            if len(ids) - 1 > context_length:
                # Truncate cleanly from right while ensuring non-empty response targets remain
                ids = ids[:context_length + 1]
                labels = labels[:context_length + 1]

            x = ids[:-1]
            y = labels[1:]
            content_targets = [t for t in y if t != IGNORE_INDEX and t not in special_non_content]
            assistant_visible = "".join(
                str(m.get("content", "")) for m in conv["messages"] if m.get("role") == "assistant" and not m.get("tool_calls")
            )
            has_tool_calls = any(bool(m.get("tool_calls")) for m in conv["messages"] if m.get("role") == "assistant")
            if not content_targets or (not has_tool_calls and not assistant_visible.strip()):
                raise ValueError("Empty-target SFT example rejected: no non-whitespace assistant content supervised")

            pad_len = context_length - len(x)
            if pad_len > 0:
                x.extend([pad_id] * pad_len)
                y.extend([IGNORE_INDEX] * pad_len)
            samples.append((torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)))

        payload = {
            "samples": samples,
            "split": split_name,
            "held_out": split_name != "train",
            "dataset_version": "sft-multiturn-v5",
            "context_length": context_length,
            "vocab_size": tokenizer.get_vocab_size(),
            "tokenizer_path": portable_path_string(tok_file),
            "tokenizer_sha256": tok_sha,
            "eos_token_id": eos_id,
            "pad_token_id": pad_id,
            "label_ignore_index": IGNORE_INDEX,
            "record_count": len(samples),
            "manifest_sha256": hashlib.sha256(
                f"sft-multiturn-v5:{split_name}:{tok_sha}:{len(samples)}".encode("utf-8")
            ).hexdigest(),
            "documents": [
                {
                    "normalized_content_sha256": hashlib.sha256(
                        json.dumps(conv["messages"], sort_keys=True, default=str).encode("utf-8")
                    ).hexdigest()
                }
                for conv in split_convs
            ],
        }
        dest = output_dir / f"sft_{split_name}.pt"
        save_dataset(payload, dest, exclusive=True)
        out_paths[split_name] = dest
    return out_paths


def compute_eos_collapse_metrics(
    model: Union[VeyraPrime, Veyra005ForCausalLM],
    samples: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    eos_token_id: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure average predicted P(EOS) and greedy EOS prediction fraction on supervised non-EOS positions."""
    was_training = model.training
    model.eval()
    eos_probs: List[float] = []
    greedy_eos_hits = 0
    total_non_eos_positions = 0
    try:
        with torch.no_grad():
            for x, y in samples[:16]:
                xb = x.unsqueeze(0).to(device)
                yb = y.unsqueeze(0).to(device)
                logits = model(xb)
                probs = F.softmax(logits.float(), dim=-1)
                non_eos_mask = (yb != IGNORE_INDEX) & (yb != eos_token_id)
                count = int(non_eos_mask.sum().item())
                if count == 0:
                    continue
                p_eos = probs[:, :, eos_token_id][non_eos_mask]
                eos_probs.extend(p_eos.cpu().tolist())
                preds = logits.argmax(dim=-1)[non_eos_mask]
                greedy_eos_hits += int((preds == eos_token_id).sum().item())
                total_non_eos_positions += count
    finally:
        model.train(was_training)

    mean_p_eos = sum(eos_probs) / len(eos_probs) if eos_probs else 0.0
    greedy_eos_rate = greedy_eos_hits / max(1, total_non_eos_positions)
    collapsed = mean_p_eos > 0.85 or greedy_eos_rate > 0.80
    return {
        "mean_p_eos_on_content": round(mean_p_eos, 6),
        "greedy_eos_rate_on_content": round(greedy_eos_rate, 6),
        "evaluated_content_positions": total_non_eos_positions,
        "eos_collapsed": collapsed,
    }


def run_sft_experiment(
    base_checkpoint: Path,
    sft_train_path: Path,
    sft_val_path: Path,
    output_dir: Path,
    *,
    general_val_path: Optional[Path] = None,
    steps: int = 20,
    batch_size: int = 4,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run supervised fine-tuning with pre/post validation, general-LM retention check, and EOS-collapse gate."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite SFT output directory: {output_dir}")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = load_dataset(Path(sft_train_path))
    val_ds = load_dataset(Path(sft_val_path))

    tok_path = resolve_portable_path(train_ds["tokenizer_path"])
    model, base_state, config = load_any_checkpoint(base_checkpoint, device=device, verify_tokenizer_path=tok_path)
    eos_id = int(train_ds["eos_token_id"])

    from ml.training.train_loop import evaluate as eval_loss

    pre_sft_val_loss = eval_loss(model, val_ds["samples"], device=device, batch_size=batch_size)
    pre_eos = compute_eos_collapse_metrics(model, val_ds["samples"], eos_id, device)
    pre_gen_loss = None
    gen_samples = None
    if general_val_path is not None and general_val_path.is_file():
        gen_samples = load_dataset(Path(general_val_path))["samples"]
        pre_gen_loss = eval_loss(model, gen_samples, device=device, batch_size=batch_size)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    train_samples = train_ds["samples"]
    losses: List[float] = []
    t0 = time.time()

    for _ in range(steps):
        batch = [train_samples[rng.randrange(len(train_samples))] for _ in range(batch_size)]
        xb = torch.stack([b[0] for b in batch]).to(device)
        yb = torch.stack([b[1] for b in batch]).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss((xb, yb))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(float(loss.item()))

    post_sft_val_loss = eval_loss(model, val_ds["samples"], device=device, batch_size=batch_size)
    post_eos = compute_eos_collapse_metrics(model, val_ds["samples"], eos_id, device)
    post_gen_loss = eval_loss(model, gen_samples, device=device, batch_size=batch_size) if gen_samples else None

    # Candidate promotion check: never accept if EOS collapsed or validation degraded severely
    general_lm_preserved = True
    if pre_gen_loss is not None and post_gen_loss is not None:
        general_lm_preserved = post_gen_loss <= pre_gen_loss * 1.25

    candidate_viable = (
        not post_eos["eos_collapsed"]
        and post_sft_val_loss < pre_sft_val_loss
        and general_lm_preserved
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    cfg_dict = config.to_dict() if hasattr(config, "to_dict") else {
        "architecture_version": "veyra-004",
        "vocab_size": config.vocab_size,
        "context_length": config.context_length,
        "embed_dim": config.embed_dim,
        "num_layers": config.num_layers,
        "num_heads": config.num_heads,
        "hidden_dim": config.hidden_dim,
    }
    meta = {
        "stage": "sft",
        "status": "Candidate" if candidate_viable else "Experimental",
        "candidate_viable": candidate_viable,
        "parent_checkpoint": base_checkpoint.as_posix(),
        "architecture_version": cfg_dict.get("architecture_version", "veyra-005"),
        "config": cfg_dict,
        "vocab_size": config.vocab_size,
        "tokenizer_path": train_ds["tokenizer_path"],
        "tokenizer_sha256": train_ds["tokenizer_sha256"],
        "dataset_manifest_sha256": train_ds.get("manifest_sha256"),
        "dataset_file_sha256": hashlib.sha256(Path(sft_train_path).read_bytes()).hexdigest(),
        "training_document_hashes": sorted(
            {
                doc["normalized_content_sha256"]
                for doc in train_ds.get("documents", [])
                if isinstance(doc, dict) and isinstance(doc.get("normalized_content_sha256"), str)
            }
        ),
        "step": steps,
        "pre_sft_val_loss": pre_sft_val_loss,
        "post_sft_val_loss": post_sft_val_loss,
        "pre_general_val_loss": pre_gen_loss,
        "post_general_val_loss": post_gen_loss,
        "pre_eos_metrics": pre_eos,
        "post_eos_metrics": post_eos,
        "train_losses": losses,
        "wall_time_s": time.time() - t0,
    }
    ckpt_path = save_safetensors_checkpoint(output_dir, model, metadata=meta)
    return {"checkpoint_path": ckpt_path.as_posix(), **meta}


def _sequence_logprob_and_nll(
    model: Union[VeyraPrime, Veyra005ForCausalLM],
    x: torch.Tensor,
    y: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (sum_logprob, mean_logprob, nll_loss) over non-ignored response tokens."""
    logits = model(x)  # (B, T, V)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = y != IGNORE_INDEX
    safe_targets = y.clamp_min(0)
    token_lp = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1) * mask.float()
    lengths = mask.float().sum(dim=-1).clamp_min(1.0)
    sum_lp = token_lp.sum(dim=-1)
    mean_lp = sum_lp / lengths
    nll = -mean_lp.mean()
    return sum_lp, mean_lp, nll


def run_preference_optimization(
    sft_checkpoint: Path,
    preference_pairs: Sequence[Dict[str, Any]],
    tokenizer_path: Path,
    output_dir: Path,
    *,
    method: str = "dpo",
    beta: float = 0.1,
    orpo_lambda: float = 0.2,
    steps: int = 15,
    batch_size: int = 2,
    lr: float = 1e-4,
    context_length: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train DPO (frozen reference model) or ORPO (reference-free odds-ratio) on verified (prompt, chosen, rejected) triples."""
    if method not in ("dpo", "orpo"):
        raise ValueError("method must be 'dpo' or 'orpo'")
    if len(preference_pairs) < 3:
        raise ValueError("At least 3 preference pairs are required (train + held-out eval)")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite preference output directory: {output_dir}")

    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_file = resolve_portable_path(tokenizer_path)
    tok = Tokenizer.from_file(str(tok_file))
    tok_sha = hashlib.sha256(tok_file.read_bytes()).hexdigest()
    pad_id = tok.token_to_id(SPECIAL_TOKENS.pad)
    tpl = VeyraChatTemplate()

    encoded_pairs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for idx, item in enumerate(preference_pairs):
        if item.get("rights_verified") is not True:
            raise ValueError(f"Preference pair {idx} must have rights_verified=True")
        prompt = str(item["prompt"]).strip()
        chosen = str(item["chosen"]).strip()
        rejected = str(item["rejected"]).strip()
        if not prompt or not chosen or not rejected or chosen == rejected:
            raise ValueError(f"Invalid preference pair at index {idx}")

        c_ids, c_lbl = tpl.encode_supervised_conversation(
            tok, [{"role": "user", "content": prompt}, {"role": "assistant", "content": chosen}]
        )
        r_ids, r_lbl = tpl.encode_supervised_conversation(
            tok, [{"role": "user", "content": prompt}, {"role": "assistant", "content": rejected}]
        )

        def _pad_pair(ids: List[int], lbl: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
            ids_c = ids[:context_length + 1]
            lbl_c = lbl[:context_length + 1]
            x = ids_c[:-1]
            y = lbl_c[1:]
            pad_n = context_length - len(x)
            if pad_n > 0:
                x.extend([pad_id] * pad_n)
                y.extend([IGNORE_INDEX] * pad_n)
            return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

        cx, cy = _pad_pair(c_ids, c_lbl)
        rx, ry = _pad_pair(r_ids, r_lbl)
        encoded_pairs.append((cx, cy, rx, ry))

    n_val = max(1, len(encoded_pairs) // 4)
    train_pairs = encoded_pairs[:-n_val]
    val_pairs = encoded_pairs[-n_val:]

    policy_model, _, config = load_any_checkpoint(sft_checkpoint, device=device, verify_tokenizer_path=tok_file)
    ref_model = None
    if method == "dpo":
        ref_model = copy.deepcopy(policy_model).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    def _eval_pref_accuracy(m: Union[VeyraPrime, Veyra005ForCausalLM], pairs: list) -> float:
        m.eval()
        wins = 0
        with torch.no_grad():
            for cx, cy, rx, ry in pairs:
                _, c_mlp, _ = _sequence_logprob_and_nll(m, cx.unsqueeze(0).to(device), cy.unsqueeze(0).to(device))
                _, r_mlp, _ = _sequence_logprob_and_nll(m, rx.unsqueeze(0).to(device), ry.unsqueeze(0).to(device))
                if float(c_mlp.item()) > float(r_mlp.item()):
                    wins += 1
        return wins / max(1, len(pairs))

    pre_val_pref_acc = _eval_pref_accuracy(policy_model, val_pairs)
    pre_train_pref_acc = _eval_pref_accuracy(policy_model, train_pairs)

    optimizer = AdamW(policy_model.parameters(), lr=lr, weight_decay=0.01)
    policy_model.train()
    losses: List[float] = []

    for _ in range(steps):
        batch = [train_pairs[rng.randrange(len(train_pairs))] for _ in range(min(batch_size, len(train_pairs)))]
        cx_b = torch.stack([b[0] for b in batch]).to(device)
        cy_b = torch.stack([b[1] for b in batch]).to(device)
        rx_b = torch.stack([b[2] for b in batch]).to(device)
        ry_b = torch.stack([b[3] for b in batch]).to(device)

        optimizer.zero_grad(set_to_none=True)
        pi_c_sum, pi_c_mean, nll_c = _sequence_logprob_and_nll(policy_model, cx_b, cy_b)
        pi_r_sum, pi_r_mean, _ = _sequence_logprob_and_nll(policy_model, rx_b, ry_b)

        if method == "dpo":
            with torch.no_grad():
                ref_c_sum, _, _ = _sequence_logprob_and_nll(ref_model, cx_b, cy_b)
                ref_r_sum, _, _ = _sequence_logprob_and_nll(ref_model, rx_b, ry_b)
            logits_diff = beta * ((pi_c_sum - ref_c_sum) - (pi_r_sum - ref_r_sum))
            loss = -F.logsigmoid(logits_diff).mean()
        else:
            # ORPO: SFT NLL + lambda * (-log sigmoid(log(odds_chosen / odds_rejected)))
            log_odds_c = pi_c_mean - torch.log1p(-torch.exp(pi_c_mean.clamp(max=-1e-6)))
            log_odds_r = pi_r_mean - torch.log1p(-torch.exp(pi_r_mean.clamp(max=-1e-6)))
            or_loss = -F.logsigmoid(log_odds_c - log_odds_r).mean()
            loss = nll_c + orpo_lambda * or_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))

    post_val_pref_acc = _eval_pref_accuracy(policy_model, val_pairs)
    post_train_pref_acc = _eval_pref_accuracy(policy_model, train_pairs)

    output_dir.mkdir(parents=True, exist_ok=False)
    cfg_dict = config.to_dict() if hasattr(config, "to_dict") else {"architecture_version": "veyra-004"}
    meta = {
        "stage": f"preference_{method}",
        "method": method,
        "status": "Candidate" if post_val_pref_acc >= pre_val_pref_acc else "Experimental",
        "parent_checkpoint": sft_checkpoint.as_posix(),
        "architecture_version": cfg_dict.get("architecture_version", "veyra-005"),
        "config": cfg_dict,
        "vocab_size": config.vocab_size,
        "tokenizer_path": portable_path_string(tok_file),
        "tokenizer_sha256": tok_sha,
        "step": steps,
        "pre_train_preference_accuracy": pre_train_pref_acc,
        "post_train_preference_accuracy": post_train_pref_acc,
        "pre_val_preference_accuracy": pre_val_pref_acc,
        "post_val_preference_accuracy": post_val_pref_acc,
        "losses": losses,
    }
    ckpt_path = save_safetensors_checkpoint(output_dir, policy_model, metadata=meta)
    return {"checkpoint_path": ckpt_path.as_posix(), **meta}
