#!/usr/bin/env python3
"""Free remote Soren training on HF Jobs cpu-basic (2 vCPU / 16 GB, FREE flavor).

Trains the real Soren-125M architecture (124,278,528 params) on licensed text:
this repository's own README/docs/code comments (repo-owner authored) plus the
repo's existing processed datasets. A fresh BPE tokenizer is trained on that
corpus and bound to the checkpoint. The model is initialised from scratch.

Honest scope: repo text is ~0.84 MB, so this is a small-data training run. It
produces a real, reloadable checkpoint that can be served, but the model will
be weak (it cannot be smart from <1 MB of text). Real capability needs a large
licensed corpus and GPU pretraining, which remain budget-gated.

Run remotely with:
    hf jobs uv run --flavor cpu-basic --timeout 2h \
        --with torch --with tokenizers --with safetensors --with huggingface-hub \
        --with psutil --with numpy --with pyyaml \
        scripts/free_remote_train.py [--steps N] [--seq-len 256] [--batch-size 1]

Env:
    HF_TOKEN   required only for checkpoint upload (passed as job secret)
    SOREN_UPLOAD_REPO  destination model repo (default eliosmernica15/soren-models)
"""
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch",
#     "tokenizers<1.0",
#     "safetensors",
#     "huggingface-hub",
#     "psutil",
#     "numpy",
#     "pyyaml",
# ]
# ///
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clone_repo(dest: Path, commit: str) -> Path:
    if not (dest / ".git").exists():
        subprocess.run(
            ["git", "clone", "--quiet", "https://github.com/eliosmernica15/veyra-labs.git", str(dest)],
            check=True,
        )
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", commit], check=True)
    return dest


def collect_corpus(repo: Path) -> Path:
    texts: list[str] = []
    for pat in ("README.md", "docs/**/*.md", "ml/**/*.py", "scripts/*.py", "apps/**/*.py"):
        for path in sorted(repo.glob(pat)):
            if path.is_file():
                try:
                    texts.append(path.read_text(encoding="utf-8"))
                except (UnicodeDecodeError, OSError):
                    texts.append(path.read_text(encoding="utf-8", errors="replace"))
    corpus = Path("/tmp/soren_corpus.txt")
    corpus.write_text("\n\n".join(texts), encoding="utf-8")
    return corpus


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workdir", default="/tmp/soren-run")
    ap.add_argument("--commit", default=os.environ.get("SOREN_SOURCE_COMMIT", "master"))
    ap.add_argument("--repo-url", default="https://github.com/eliosmernica15/veyra-labs.git")
    ap.add_argument("--upload-repo", default=os.environ.get("SOREN_UPLOAD_REPO", "eliosmernica15/soren-models"))
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    started = time.time()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    repo = workdir / "repo"
    if not (repo / ".git").exists():
        subprocess.run(["git", "clone", "--quiet", args.repo_url, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--quiet", args.commit], check=True)
    sys.path.insert(0, str(repo))

    import torch
    from tokenizers import Tokenizer

    from ml.models.loader import save_safetensors_checkpoint
    from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
    from ml.tokenizer.train_tokenizer import SPECIAL_TOKENS, train_tokenizer

    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    corpus = REPO_ROOT / "corpus.txt"
    if not corpus.exists() or corpus.stat().st_size == 0:
        corpus = collect_corpus(repo)
    print(f"corpus bytes={corpus.stat().st_size}", flush=True)

    tokenizer = train_tokenizer(corpus, vocab_size=args.vocab_size)
    actual_vocab = tokenizer.get_vocab_size()
    tok_path = workdir / "tokenizer.json"
    tokenizer.save(str(tok_path))
    tok_sha = _sha256(tok_path)
    print(f"tokenizer vocab={actual_vocab} sha256={tok_sha}", flush=True)

    specials = {t: tokenizer.token_to_id(t) for t in SPECIAL_TOKENS}
    eos_id = tokenizer.token_to_id("</s>") or 0

    text = corpus.read_text(encoding="utf-8", errors="replace")
    ids = tokenizer.encode(text).ids
    seq = args.seq_len
    chunks = [ids[i : i + seq] for i in range(0, max(0, len(ids) - seq), seq)]
    if not chunks:
        print("ERROR: corpus too small for one training window", flush=True)
        return 2
    print(f"tokens={len(ids)} windows={len(chunks)} seq_len={seq}", flush=True)

    config = Veyra007Config(
        architecture_version="veyra-007",
        vocab_size=actual_vocab,
        context_length=seq,
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        num_kv_heads=4,
        intermediate_dim=2816,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_num_heads=2,
        mtp_loss_weight=0.25,
        num_shared_experts=0,
        num_routed_experts=0,
        num_experts_per_tok=2,
        hybrid_linear_attention=False,
    )
    model = Veyra007ForCausalLM(config)
    params = model.num_parameters()
    assert params == config.param_estimate(), (params, config.param_estimate())
    print(f"params={params:,} active_per_token={config.active_params_per_token():,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(42)
    model.train()
    losses: list[float] = []
    step_t0 = time.time()
    for step in range(args.steps):
        window = chunks[rng.randrange(len(chunks))]
        x = torch.tensor([window], dtype=torch.long)
        y = torch.tensor([window[1:] + [eos_id]], dtype=torch.long)
        loss = model.compute_loss((x, y))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if (step + 1) % 10 == 0 or step == 0:
            print(f"step {step+1}/{args.steps} loss={losses[-1]:.4f} elapsed={time.time()-step_t0:.1f}s", flush=True)

    out_dir = workdir / "soren-125m-v0.1"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors_checkpoint(
        out_dir,
        model,
        {
            "architecture_version": "veyra-007",
            "model_id": "soren-125m-v0.1",
            "config": config.to_dict(),
            "vocab_size": actual_vocab,
            "tokenizer_sha256": tok_sha,
            "training": {
                "source": "free remote CPU training (HF Jobs cpu-basic, FREE flavor)",
                "corpus_bytes": corpus.stat().st_size,
                "tokens": len(ids),
                "steps": args.steps,
                "seq_len": seq,
                "final_loss": losses[-1] if losses else None,
                "mean_loss_last_10": sum(losses[-10:]) / min(10, len(losses)) if losses else None,
                "wall_time_s": round(time.time() - started, 1),
            },
        },
    )
    shutil.copy2(tok_path, out_dir / "tokenizer.json")
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "eos_token": "</s>",
                "pad_token": "<pad>",
                "bos_token": "<s>",
                "unk_token": "<unk>",
                "chat_template": (
                    "{% for m in messages %}<|" + "{{ m.role }}|>" + "{{ m.content }}"
                    + "<|eot|>\n{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    manifest = {
        p.relative_to(out_dir).as_posix(): {"sha256": _sha256(p), "bytes": p.stat().st_size}
        for p in sorted(out_dir.rglob("*"))
        if p.is_file()
    }
    (out_dir / "manifest.json").write_text(json.dumps({"files": manifest}, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"params": params, "actual_vocab": actual_vocab, "losses_tail": losses[-5:],
                      "out_dir": str(out_dir), "files": sorted(manifest)}, indent=2), flush=True)

    if not args.no_upload:
        token = os.environ.get("HF_TOKEN", "")
        if not token:
            print("ERROR: HF_TOKEN secret required for upload", flush=True)
            return 3
        env = dict(os.environ)
        env["HF_TOKEN"] = token
        for path in sorted(out_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(out_dir).as_posix()
                subprocess.run(
                    ["hf", "upload", args.upload_repo, str(path), f"soren-125m-v0.1/{rel}",
                     "--repo-type", "model", "--commit-message", "Soren-125M free remote CPU training (WP45)"],
                    check=True, env=env,
                )
                print(f"uploaded soren-125m-v0.1/{rel}", flush=True)
    print(f"DONE wall_time_s={time.time()-started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
