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
    ap.add_argument("--resume-from", default="", help="HF repo subdir to resume from, e.g. soren-125m-v0.1 (weights-only if no optimizer.pt)")
    ap.add_argument("--target-steps", type=int, default=0, help="cumulative step target; 0 = run --steps more steps")
    ap.add_argument("--save-interval", type=int, default=0, help="also save optimizer.pt every N steps (0 = final only)")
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

    # --- optional resume from the previous checkpoint on the Hub ----------
    resume_meta: dict = {}
    resume_opt_path: Path | None = None
    prior_steps = 0
    if args.resume_from:
        from huggingface_hub import hf_hub_download

        remote = args.resume_from.rstrip("/")
        print(f"resuming from {args.upload_repo}:{remote}", flush=True)
        base = hf_hub_download(args.upload_repo, f"{remote}/manifest.json", repo_type="model")
        expected = json.loads(Path(base).read_text(encoding="utf-8"))["files"]
        resumed_dir = workdir / "resume"
        resumed_dir.mkdir(parents=True, exist_ok=True)
        for rel, info in expected.items():
            local = resumed_dir / rel
            local.parent.mkdir(parents=True, exist_ok=True)
            got = Path(hf_hub_download(args.upload_repo, f"{remote}/{rel}", repo_type="model", local_dir=str(workdir / "resume-dl")))
            src_local = workdir / "resume-dl" / remote / rel
            if src_local.is_file():
                shutil.copy2(src_local, local)
            if _sha256(local) != info["sha256"]:
                print(f"ERROR: sha256 mismatch on resume file {rel}", flush=True)
                return 2
        resume_meta = json.loads((resumed_dir / "metadata.json").read_text(encoding="utf-8"))
        prior_steps = int((resume_meta.get("training") or {}).get("steps", 0) or 0)
        opt_candidate = resumed_dir / "optimizer.pt"
        resume_opt_path = opt_candidate if opt_candidate.is_file() else None
        print(f"resume: prior_steps={prior_steps} optimizer={'yes' if resume_opt_path else 'weights-only'}", flush=True)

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

    if resume_meta and str(resume_meta.get("tokenizer_sha256", "")) != tok_sha:
        print("WARNING: retrained tokenizer differs from resumed checkpoint tokenizer; "
              "embedding resize would be required - refusing to silently corrupt weights. "
              "Resume requires the identical corpus+vocab (deterministic trainer).", flush=True)
        return 2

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

    if resume_meta:
        from safetensors.torch import load_file

        state = load_file(str(workdir / "resume" / "model.safetensors"))
        incompatible = model.load_state_dict(state, strict=False)
        print(f"resume weights loaded missing={list(incompatible.missing_keys)} unexpected={list(incompatible.unexpected_keys)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    if resume_opt_path is not None:
        try:
            opt.load_state_dict(torch.load(str(resume_opt_path), map_location="cpu", weights_only=False))
            print("resume optimizer state restored", flush=True)
        except Exception as exc:  # noqa: BLE001 - weights-only resume is still valid
            print(f"WARNING: optimizer resume failed ({exc}); continuing weights-only", flush=True)
    steps_to_run = args.steps
    if args.target_steps > 0:
        steps_to_run = max(0, args.target_steps - prior_steps)
    print(f"prior_steps={prior_steps} steps_to_run={steps_to_run} target={args.target_steps or 'n/a'}", flush=True)
    rng = random.Random(42)
    model.train()
    losses: list[float] = []
    step_t0 = time.time()
    for step in range(steps_to_run):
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
            print(f"step {step+1}/{steps_to_run} loss={losses[-1]:.4f} elapsed={time.time()-step_t0:.1f}s", flush=True)
        if args.save_interval > 0 and (step + 1) % args.save_interval == 0:
            mid = workdir / "soren-125m-v0.1" / "optimizer.pt"
            mid.parent.mkdir(parents=True, exist_ok=True)
            torch.save(opt.state_dict(), mid)
            print(f"saved optimizer.pt at step {step+1}", flush=True)

    cumulative_steps = prior_steps + len(losses)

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
                "source": "free remote CPU training (GitHub-hosted runner, free public-repo minutes)",
                "corpus_bytes": corpus.stat().st_size,
                "tokens": len(ids),
                "steps": cumulative_steps,
                "steps_this_run": len(losses),
                "prior_steps": prior_steps,
                "seq_len": seq,
                "final_loss": losses[-1] if losses else None,
                "mean_loss_last_10": sum(losses[-10:]) / min(10, len(losses)) if losses else None,
                "wall_time_s": round(time.time() - started, 1),
            },
        },
    )
    shutil.copy2(tok_path, out_dir / "tokenizer.json")
    torch.save(opt.state_dict(), out_dir / "optimizer.pt")
    (out_dir / "training_history.json").write_text(
        json.dumps(
            {
                "prior_steps": prior_steps,
                "cumulative_steps": cumulative_steps,
                "losses": losses,
                "final_loss": losses[-1] if losses else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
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
