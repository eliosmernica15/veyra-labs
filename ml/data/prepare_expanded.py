#!/usr/bin/env python3
"""Reusable expanded dataset preparation pipeline (Part 4, 5, 7, 8)."""
from __future__ import annotations
import argparse
import hashlib
import logging
from pathlib import Path
import torch
from ml.data.serialization import save_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("veyra.data")

# Token encoding for synthetic architecture smoke tests; this is not a production tokenizer.
def _rough_token_ids(text: str, vocab_size: int) -> list[int]:
    if vocab_size <= 10:
        raise ValueError("vocab_size must be greater than 10")
    words = text.lower().split()
    ids = []
    for w in words:
        w = ''.join(ch for ch in w if ch.isalnum())
        if not w: continue
        digest = hashlib.sha256(w.encode("utf-8")).digest()
        word_id = int.from_bytes(digest[:8], "big")
        ids.append((word_id % (vocab_size - 10)) + 5)
    return ids


def rough_encode(text: str, vocab_size: int = 512, seq_len: int = 64) -> torch.Tensor:
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    ids = _rough_token_ids(text, vocab_size)
    # Pad / truncate to seq_len consistently
    if len(ids) < seq_len:
        ids += [0] * (seq_len - len(ids))
    else:
        ids = ids[:seq_len]
    return torch.tensor(ids, dtype=torch.long)

def build_example(instruction: str, answer: str, vocab_size: int = 512, seq_len: int = 64) -> tuple:
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    prompt_ids = _rough_token_ids(instruction, vocab_size)[:seq_len - 1]
    answer_ids = _rough_token_ids(answer, vocab_size)
    if not prompt_ids:
        raise ValueError("instruction must contain at least one token")
    if not answer_ids:
        raise ValueError("answer must contain at least one token")

    answer_ids = answer_ids[:seq_len - len(prompt_ids)]
    sequence = prompt_ids + answer_ids + [1]
    inputs = sequence[:-1]
    targets = [
        sequence[index + 1] if index + 1 >= len(prompt_ids) else -1
        for index in range(len(inputs))
    ]
    inputs += [0] * (seq_len - len(inputs))
    targets += [-1] * (seq_len - len(targets))
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)

def generate_expanded_dataset(output_path: Path = Path("datasets/processed/v3/train_expanded.pt"),
                              val_path: Path = Path("datasets/processed/v3/val_expanded.pt"),
                              vocab_size: int = 512, seq_len: int = 64,
                              target_train: int = 400, target_val: int = 100,
                              smoke_test: bool = False):
    if not smoke_test:
        raise ValueError("Synthetic expanded data requires explicit smoke_test=True")
    logger.info("Generating synthetic smoke-test examples (v3 pipeline)")
    examples = []

    # --- Category 1: Conversation / greeting (~40) ---
    for i in range(40):
        examples.append(build_example("hi how are you", f"I'm doing well, thank you. How can I help? (example {i+1})", vocab_size, seq_len))
        # Variations
        examples.append(build_example("hello there", f"Hello! I'm ready to assist. (variation {i+1})", vocab_size, seq_len))

    # --- Category 2: Simple arithmetic (~60) ---
    for a,b in [(2,2),(3,4),(5,6),(10,10),(15,3),(20,4)]:
        examples.append(build_example(f"What is {a} + {b}?", f"{a}+{b} = {a+b}.", vocab_size, seq_len))
        examples.append(build_example(f"What is {a} times {b}?", f"{a}*{b} = {a*b}.", vocab_size, seq_len))
        examples.append(build_example(f"What is {a+b} minus {b}?", f"{a+b}-{b} = {a}.", vocab_size, seq_len))

    # --- Category 3: Explanations (~70) ---
    for i in range(70):
        examples.append(build_example("Explain what Python is in two sentences.", "Python is a programming language used for web apps and data. It has simple syntax and many libraries.", vocab_size, seq_len))
        examples.append(build_example("What is a database in one sentence?", "A database stores structured data for retrieval and management.", vocab_size, seq_len))

    # --- Category 4: Instruction formatting / bullets (~50) ---
    for i in range(50):
        examples.append(build_example("Reply with exactly three bullet points about computers.", "- Computers process data quickly.\n- They store information in memory.\n- They connect through networks.", vocab_size, seq_len))
        examples.append(build_example("List three colors.", "- Red\n- Blue\n- Green", vocab_size, seq_len))

    # --- Category 5: Code generation / fix (~80) ---
    code_examples = [
        ("Write a Python function that adds two numbers.", "def add(a,b):\n    return a+b"),
        ("Write a Python function that subtracts two numbers.", "def sub(a,b):\n    return a-b"),
        ("Fix this code: def add(a, b)\n    return a + b", "Fixed: add correct indentation and add return (already correct in original; fix missing colon/indent)."),
    ]
    for instr, ans in code_examples:
        for _ in range(20):
            examples.append(build_example(instr, ans, vocab_size, seq_len))

    # --- Category 6: Reasoning / multi-step (~60) ---
    for angle, result in [("If a car drives 60 mph for 2 hours, how far?","120 miles (60*2=120)."),
                          ("If 3 apples cost $2, what do 6 cost?","$4 (2*2=4)."),
                          ("What is 25 divided by 5?","5."),
                          ("What is 100 minus 30?","70.")]:
        for _ in range(15):
            examples.append(build_example(angle, result, vocab_size, seq_len))

    # --- Category 7: Generalization / unseen (~100) ---
    for i in range(100):
        examples.append(build_example(f"What is {10+i} plus {5+i}?", f"{10+i}+{5+i} = {15+2*i}.", vocab_size, seq_len))
        examples.append(build_example(f"Write a function that multiplies two inputs.", f"def mul(a,b): return a*b", vocab_size, seq_len))

    # Actual count estimate: ~40+120+140+100+160+60+200 ≈ 820 examples before split
    # Let's trim to target_train + target_val explicitly by taking first N
    # (This is a pipeline build; full 500+ can be enlarged; here we build substantial set)
    # Adjust count: take first target_train + target_val
    total = len(examples)
    train_samples = examples[:target_train]
    val_samples = examples[target_train:target_train+target_val]
    logger.info(f"Built expanded dataset: total examples={total}, train={len(train_samples)}, val={len(val_samples)}, vocab_size={vocab_size}, seq_len={seq_len}")

    # Save with full provenance
    train_data = {"samples": train_samples, "tokenizer_path": "datasets/processed/tokenizer_veyra002.json", "vocab_size": vocab_size, "version": "v3-expanded-synthetic-smoke", "source": "synthetic_smoke_test", "license": "synthetic local examples; not a licensed corpus", "deduped": False, "provenance": "synthetic examples embedded in the smoke-test generator", "synthetic_smoke_test": True, "split": "train"}
    val_data = {"samples": val_samples, "tokenizer_path": "datasets/processed/tokenizer_veyra002.json", "vocab_size": vocab_size, "version": "v3-expanded-synthetic-smoke", "source": "synthetic_smoke_test", "license": "synthetic local examples; not a licensed corpus", "provenance": "synthetic examples embedded in the smoke-test generator", "synthetic_smoke_test": True, "split": "val", "held_out": True}
    save_dataset(train_data, output_path)
    save_dataset(val_data, val_path)
    logger.info(f"Saved: {output_path} ({len(train_samples)} train) and {val_path} ({len(val_samples)} val)")
    return output_path, val_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        required=True,
        help="explicitly generate synthetic smoke-test examples",
    )
    args = parser.parse_args()
    generate_expanded_dataset(smoke_test=args.smoke_test)
