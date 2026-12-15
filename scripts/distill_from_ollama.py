#!/usr/bin/env python3
"""Use a local Ollama model as teacher to build Veyra distill pairs.

Ollama/Qwen weights cannot be copied into VeyraPrime (different architecture).
This script treats the Ollama model as a *teacher*: prompts → responses → JSONL
that the existing distillation helpers can consume for student training.

Example:
  python3 scripts/distill_from_ollama.py \\
    --prompts datasets/raw/distill_prompts.txt \\
    --out datasets/processed/distill_ollama.jsonl \\
    --model veyra
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.capabilities.distillation import DistillPair, build_pair, pairs_to_jsonl  # noqa: E402

DEFAULT_OLLAMA = "http://127.0.0.1:11434"


def _complete(base: str, model: str, prompt: str, *, max_tokens: int, temperature: float) -> str:
    url = f"{base.rstrip('/')}/v1/chat/completions"
    response = requests.post(
        url,
        headers={"Authorization": "Bearer ollama", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _load_prompts(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    prompts = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if not prompts:
        raise SystemExit(f"No prompts found in {path}")
    return prompts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True, help="One prompt per line")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--model", default="veyra", help="Ollama teacher model name")
    parser.add_argument("--base-url", default=DEFAULT_OLLAMA, help="Ollama host")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--limit", type=int, default=0, help="Optional max prompts (0 = all)")
    args = parser.parse_args()

    prompts = _load_prompts(args.prompts)
    if args.limit > 0:
        prompts = prompts[: args.limit]

    pairs: list[DistillPair] = []
    for index, prompt in enumerate(prompts, start=1):
        print(f"[{index}/{len(prompts)}] teacher ← {prompt[:72]!r}", flush=True)
        try:
            answer = _complete(
                args.base_url,
                args.model,
                prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
        except requests.RequestException as exc:
            print(f"  skip: {exc}", flush=True)
            continue
        if not answer or not str(answer).strip():
            print("  skip: empty teacher response", flush=True)
            continue
        pairs.append(build_pair(prompt, str(answer)))

    count = pairs_to_jsonl(pairs, args.out)
    meta = {
        "teacher_model": args.model,
        "pairs": count,
        "out": str(args.out),
        "note": (
            "Teacher is Ollama/Qwen-family weights. Student remains VeyraPrime "
            "unless you fine-tune the Ollama base itself (preferred for quality)."
        ),
    }
    print(json.dumps(meta, indent=2))
    return 0 if count else 1


if __name__ == "__main__":
    raise SystemExit(main())
