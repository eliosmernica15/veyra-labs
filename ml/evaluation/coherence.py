"""Coherence metrics for Veyra-005 promote-to-chat gates."""
from __future__ import annotations

import math
import re
from typing import Any

import torch
import torch.nn.functional as F

from ml.models.transformer import VeyraPrime

# Fixed 20-prompt suite — do not change without bumping gate version
COHERENCE_PROMPTS: list[str] = [
    "The quick brown fox",
    "In the beginning,",
    "Python is a programming language that",
    "def hello():",
    "The capital of France is",
    "Once upon a time",
    "Machine learning models learn",
    "Water boils at",
    "Select * from",
    "The sun rises in the",
    "To install a package, run",
    "A function returns",
    "Because of gravity,",
    "The documentation says",
    "Error: file not found when",
    "Natural language processing",
    "The integer 42 is",
    "Write a short greeting:",
    "Instruction: say hello\nResponse:",
    "After training, the model",
]

WORD_RE = re.compile(r"[A-Za-z]{2,}")
PRINTABLE_RE = re.compile(r"^[\x09\x0a\x0d\x20-\x7e]*$")


def repetition_rate(text: str, n: int = 3) -> float:
    tokens = text.split()
    if len(tokens) < n + 1:
        return 0.0
    grams = [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - (len(set(grams)) / len(grams))


def is_readable(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 3:
        return False
    if not PRINTABLE_RE.match(stripped):
        return False
    words = WORD_RE.findall(stripped)
    if len(words) < 1:
        return False
    # Reject heavy non-letter garbage
    letter_fraction = sum(ch.isalpha() for ch in stripped) / max(len(stripped), 1)
    return letter_fraction >= 0.35


def eos_spam(generated_ids: list[int], prompt_len: int, eos_token_id: int | None) -> bool:
    if eos_token_id is None:
        return False
    new_ids = generated_ids[prompt_len:]
    if not new_ids:
        return True
    return new_ids[0] == eos_token_id or (
        len(new_ids) <= 2 and eos_token_id in new_ids
    )


@torch.no_grad()
def measure_eos_probability(
    model: VeyraPrime,
    input_ids: torch.Tensor,
    eos_token_id: int,
) -> float:
    model.eval()
    logits = model(input_ids)
    probs = F.softmax(logits[:, -1, :], dim=-1)
    return float(probs[0, eos_token_id].item())


def evaluate_coherence_suite(
    model: VeyraPrime,
    tokenizer,
    *,
    max_new_tokens: int = 40,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    seed: int = 42,
    prompts: list[str] | None = None,
) -> dict[str, Any]:
    """Run the fixed coherence suite and return aggregate + per-prompt metrics."""
    prompt_list = prompts or COHERENCE_PROMPTS
    token_to_id = getattr(tokenizer, "token_to_id", None)
    eos_token_id = token_to_id("</s>") if token_to_id is not None else None
    pad_token_id = token_to_id("<pad>") if token_to_id is not None else None
    model.eval()
    results: list[dict[str, Any]] = []
    readable_count = 0
    eos_spam_count = 0
    repetition_scores: list[float] = []
    lengths: list[int] = []
    eos_probs: list[float] = []

    for index, prompt in enumerate(prompt_list):
        encoding = tokenizer.encode(prompt, add_special_tokens=False)
        if not encoding.ids:
            results.append({"prompt": prompt, "error": "empty_encoding"})
            continue
        input_ids = torch.tensor([encoding.ids], dtype=torch.long)
        if eos_token_id is not None:
            eos_probs.append(measure_eos_probability(model, input_ids, eos_token_id))
        try:
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    seed=seed + index,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                    use_cache=True,
                )
        except ValueError as exc:
            # e.g. the prompt plus requested tokens exceeds the context window
            results.append({"prompt": prompt, "error": str(exc)})
            continue
        full_ids = output_ids[0].tolist()
        generated_text = tokenizer.decode(full_ids[len(encoding.ids) :])
        full_text = tokenizer.decode(full_ids)
        readable = is_readable(generated_text)
        spam = eos_spam(full_ids, len(encoding.ids), eos_token_id)
        rep = repetition_rate(generated_text)
        gen_len = len(full_ids) - len(encoding.ids)
        if readable:
            readable_count += 1
        if spam:
            eos_spam_count += 1
        repetition_scores.append(rep)
        lengths.append(gen_len)
        results.append({
            "prompt": prompt,
            "output": generated_text,
            "full_text": full_text,
            "readable": readable,
            "eos_spam": spam,
            "repetition_rate": rep,
            "generated_token_count": gen_len,
        })

    n = max(len(prompt_list), 1)
    mean_rep = sum(repetition_scores) / max(len(repetition_scores), 1)
    mean_len = sum(lengths) / max(len(lengths), 1)
    mean_eos_p = sum(eos_probs) / max(len(eos_probs), 1) if eos_probs else float("nan")
    return {
        "suite_version": "veyra005-coherence-v1",
        "prompt_count": len(prompt_list),
        "readable_count": readable_count,
        "readable_fraction": readable_count / n,
        "eos_spam_count": eos_spam_count,
        "eos_spam_fraction": eos_spam_count / n,
        "mean_repetition_rate": mean_rep,
        "mean_generated_length": mean_len,
        "mean_eos_probability": mean_eos_p,
        "per_prompt": results,
    }


def pass_coherence_gate(
    metrics: dict[str, Any],
    *,
    min_readable_fraction: float = 0.55,
    max_eos_spam_fraction: float = 0.35,
    max_mean_repetition: float = 0.55,
    min_mean_length: float = 4.0,
    max_mean_eos_probability: float = 0.85,
) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if metrics.get("readable_fraction", 0.0) < min_readable_fraction:
        failures.append(
            f"readable_fraction {metrics.get('readable_fraction'):.3f} < {min_readable_fraction}"
        )
    if metrics.get("eos_spam_fraction", 1.0) > max_eos_spam_fraction:
        failures.append(
            f"eos_spam_fraction {metrics.get('eos_spam_fraction'):.3f} > {max_eos_spam_fraction}"
        )
    if metrics.get("mean_repetition_rate", 1.0) > max_mean_repetition:
        failures.append(
            f"mean_repetition_rate {metrics.get('mean_repetition_rate'):.3f} > {max_mean_repetition}"
        )
    if metrics.get("mean_generated_length", 0.0) < min_mean_length:
        failures.append(
            f"mean_generated_length {metrics.get('mean_generated_length'):.3f} < {min_mean_length}"
        )
    eos_p = metrics.get("mean_eos_probability", float("nan"))
    if isinstance(eos_p, float) and math.isfinite(eos_p) and eos_p > max_mean_eos_probability:
        failures.append(f"mean_eos_probability {eos_p:.3f} > {max_mean_eos_probability}")
    return len(failures) == 0, failures
