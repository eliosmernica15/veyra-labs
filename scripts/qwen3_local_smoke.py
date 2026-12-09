#!/usr/bin/env python3
"""Opt-in local Qwen3-0.6B inference smoke. No downloads or tool execution.

This is an inspection aid, not a capability benchmark or authorization gate.
The path must contain a trusted, locally acquired, pinned upstream snapshot.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ml.foundation.hf_loader import HuggingFaceBackend
from ml.hardware.inspector import detect_hardware

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
EXPECTED = {
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="local pinned safetensors snapshot (never downloads)")
    parser.add_argument("--rights-reviewed", action="store_true", required=True,
                        help="confirm you reviewed upstream license and rights for your use")
    args = parser.parse_args()
    if not args.snapshot.is_dir():
        parser.error("snapshot must be an existing local directory")
    # Only the two upstream LFS SHA-256 values above are independently checked.
    # All other local files are hashed and reported, but not authenticated.
    backend = HuggingFaceBackend(str(args.snapshot), source_model_id=MODEL, revision=REVISION,
                                 device_map="cpu", expected_hashes=EXPECTED)
    hardware = detect_hardware(args.snapshot)
    start = time.perf_counter()
    backend.load()
    load_seconds = time.perf_counter() - start
    messages = [{"role": "user", "content": "My favorite color is teal. Say hello in one sentence."}]
    first = backend.generate_chat(messages, max_new_tokens=48, temperature=0, enable_thinking=False)
    repeat = backend.generate_chat(messages, max_new_tokens=48, temperature=0, enable_thinking=False)
    followup = None
    if first["output"].strip():
        history = messages + [{"role": "assistant", "content": first["output"]},
                              {"role": "user", "content": "What color did I mention?"}]
        followup = backend.generate_chat(history, max_new_tokens=32, temperature=0, enable_thinking=False)
    structured = backend.generate_chat([{"role": "user", "content": "Return JSON with one key named ready and boolean value true."}],
                                       max_new_tokens=32, temperature=0, enable_thinking=False)
    report = {"qualification": "Local inference smoke only; inspect outputs manually. Not a held-out benchmark, model approval, or provenance attestation.",
              "model": MODEL, "revision_claimed": REVISION, "hardware": hardware,
              "load_seconds": load_seconds, "greedy_repeated_output_equal": first["output"] == repeat["output"],
              "first": first, "followup": followup, "json_prompt": structured}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    backend.unload()


if __name__ == "__main__":
    main()
