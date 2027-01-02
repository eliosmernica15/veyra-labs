#!/usr/bin/env python3
"""Remote SFT stage for the production Soren checkpoint (WP54).

Starts from the production FineMath checkpoint already on the Hub
(``soren-125m-v0.1``), fine-tunes it briefly on teacher demonstrations with
*complete final answers only* (records truncated inside ``<think>`` are
discarded, never trained on), using the repository's assistant-only masked
SFT batch builder, and uploads the result as a **separate** checkpoint
(``soren-125m-sft-v0.1``) so the production base checkpoint is never
overwritten. The teacher is absent at inference time; the student is native.

Run remotely:
    python scripts/free_remote_sft.py \
        --base soren-125m-v0.1 \
        --demonstrations sft/Qwen/Qwen3-0.6B/52059729826/demonstrations.jsonl \
        --demonstrations sft/Qwen/Qwen3-1.7B/52068543900/demonstrations.jsonl \
        --epochs 3 --lr 1e-5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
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


def _upload_env() -> dict:
    """Env for hf upload subprocesses: SOREN_UPLOAD_TOKEN wins when set (WP72)."""
    env = dict(os.environ)
    upload_token = os.environ.get("SOREN_UPLOAD_TOKEN", "").strip()
    if upload_token:
        env["HF_TOKEN"] = upload_token
    return env


def _upload_with_retries(cmd: list[str], *, attempts: int = 4, base_delay_s: float = 30.0, env: dict | None = None) -> int:
    """hf upload with backoff retries (WP70; mirrors free_remote_train)."""
    for attempt in range(1, int(attempts) + 1):
        try:
            subprocess.run(cmd, check=True, env=env)
            return attempt
        except subprocess.CalledProcessError as exc:
            if attempt >= int(attempts):
                raise
            delay = float(base_delay_s) * (2 ** (attempt - 1))
            print(f"upload attempt {attempt} failed (exit {exc.returncode}); retrying in {delay:.0f}s", flush=True)
            time.sleep(delay)
    return int(attempts)  # unreachable


def final_answer(output: str) -> str | None:
    """Return the usable final answer from a teacher output, or None.

    Qwen3 thinking outputs are ``<think>...</think>`` followed by the answer.
    Outputs truncated inside the think block (the majority at 256 tokens)
    have no final answer and are discarded honestly.
    """
    text = output.strip()
    if "</think>" in text:
        tail = text.split("</think>", 1)[1].strip()
        return tail or None
    if "<think>" in text:
        return None
    return text or None


_CALC_ANNOTATION = re.compile(r"<<[^>]*>>")
_WHITESPACE = re.compile(r"\s+")


def normalize_prompt_text(text: str) -> str:
    """Normalize a prompt for held-out overlap checks (case/space/punct)."""
    normalized = _WHITESPACE.sub(" ", str(text).strip().lower())
    return normalized.strip(" .?!\"'")


def load_eval_prompts(tasks_dir: Path | None = None) -> set[str]:
    """Load normalized prompts from the held-out eval fixtures, if present.

    Training rows whose prompt duplicates a held-out task are excluded so
    SFT can never inflate the suite it is measured on.
    """
    root = tasks_dir or (REPO_ROOT / "tests" / "fixtures" / "soren_eval_tasks")
    prompts: set[str] = set()
    if not root.is_dir():
        return prompts
    for path in sorted(root.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            prompt = str(record.get("prompt", ""))
            if prompt:
                prompts.add(normalize_prompt_text(prompt))
    return prompts


def gsm8k_final_number(answer: str) -> str | None:
    """Extract the final numeric answer after ``####`` in a GSM8K answer."""
    if "####" not in answer:
        return None
    tail = answer.rsplit("####", 1)[1].strip().replace(",", "").replace("$", "")
    return tail or None


def clean_gsm8k_solution(answer: str) -> str:
    """Strip calculator annotations (``<<...>>``) from a GSM8K solution."""
    return _CALC_ANNOTATION.sub("", answer).strip()


def format_gsm8k_rows(question: str, answer: str, fmt: str = "full") -> list[dict]:
    """Build SFT rows from one GSM8K train example in the requested format.

    - ``full``: worked solution (annotations stripped) ending ``#### N``.
    - ``answer``: final number only, with a number-only instruction appended.
    - ``both``: the full-solution row plus the direct-answer row, so the
      student learns to follow whichever format the prompt requests.
    """
    base = {
        "teacher_model_id": "openai/gsm8k-train",
        "teacher_revision": "740312add88f781978c0658806c59bc2815b9866",
        "license_review_ref": "owner-approval-2026-12-27 (MIT; train split only)",
    }

    def _row(prompt: str, output: str) -> dict:
        return {
            "prompt": prompt,
            "output": output,
            **base,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "output_sha256": hashlib.sha256(output.encode()).hexdigest(),
        }

    rows: list[dict] = []
    if fmt in {"full", "both"}:
        rows.append(_row(question, clean_gsm8k_solution(answer)))
    if fmt in {"answer", "both"}:
        number = gsm8k_final_number(answer)
        if number:
            rows.append(_row(f"{question}\nReply with the number only.", number))
    if fmt == "full" and not rows:
        rows.append(_row(question, clean_gsm8k_solution(answer)))
    return rows


def load_usable(
    demonstrations: list[Path], *, eval_prompts: set[str] | None = None
) -> tuple[list[dict], dict[str, int]]:
    stats = {"total": 0, "usable": 0, "truncated_think": 0, "empty_answer": 0,
             "excluded_eval_overlap": 0, "teachers": {}}
    rows: list[dict] = []
    for path in demonstrations:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            stats["total"] += 1
            if eval_prompts and normalize_prompt_text(str(record.get("prompt", ""))) in eval_prompts:
                stats["excluded_eval_overlap"] += 1
                continue
            answer = final_answer(str(record.get("output", "")))
            if answer is None:
                if "<think>" in str(record.get("output", "")):
                    stats["truncated_think"] += 1
                else:
                    stats["empty_answer"] += 1
                continue
            answer = answer.strip()
            teacher = str(record.get("teacher_model_id", "unknown"))
            # Short-answer filter guards against junk teacher text, but must
            # not discard legitimate short answers: GSM8K direct-answer rows
            # are bare numbers like "42" (found live in run 52122859302,
            # where ~1,449 direct rows were wrongly dropped as "empty").
            is_numeric = bool(re.fullmatch(r"-?[\d,\.]+", answer))
            if len(answer) < 5 and teacher != "openai/gsm8k-train" and not is_numeric:
                stats["empty_answer"] += 1
                continue
            stats["teachers"][teacher] = stats["teachers"].get(teacher, 0) + 1
            stats["usable"] += 1
            rows.append(
                {
                    "prompt": str(record.get("prompt", "")).strip(),
                    "answer": answer,
                    "teacher_model_id": teacher,
                    "teacher_revision": str(record.get("teacher_revision", "")),
                    "license_review_ref": str(record.get("license_review_ref", "")),
                    "prompt_sha256": str(record.get("prompt_sha256", "")),
                    "output_sha256": str(record.get("output_sha256", "")),
                }
            )
    return rows, stats


def download_base(upload_repo: str, base: str, workdir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    manifest_path = Path(hf_hub_download(upload_repo, f"{base}/manifest.json", repo_type="model"))
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    dest = workdir / "base"
    dest.mkdir(parents=True, exist_ok=True)
    for rel, info in expected.items():
        if rel in {"optimizer.pt", "manifest.json"}:
            continue  # SFT starts a fresh optimizer; manifest cannot hash itself
        local = dest / rel
        local.parent.mkdir(parents=True, exist_ok=True)
        got = Path(hf_hub_download(upload_repo, f"{base}/{rel}", repo_type="model", local_dir=str(workdir / "base-dl")))
        src = workdir / "base-dl" / base / rel
        if src.is_file():
            shutil.copy2(src, local)
        if _sha256(local) != info["sha256"]:
            raise RuntimeError(f"sha256 mismatch on base file {rel}")
    return dest


def download_demonstrations(upload_repo: str, refs: list[str], workdir: Path) -> list[Path]:
    from huggingface_hub import hf_hub_download

    dataset_repo = os.environ.get("SOREN_DATASET_REPO", "eliosmernica15/soren-datasets")
    paths: list[Path] = []
    for i, ref in enumerate(refs):
        got = Path(hf_hub_download(dataset_repo, ref, repo_type="dataset", local_dir=str(workdir / f"demo-{i}")))
        candidate = workdir / f"demo-{i}" / ref
        paths.append(candidate if candidate.is_file() else got)
    return paths


def download_gsm8k(workdir: Path, *, max_examples: int = 2000, fmt: str = "full") -> Path:
    """Download GSM8K *train* split only and emit SFT demonstration rows.

    Rows are formatted by :func:`format_gsm8k_rows` (``full`` worked
    solution with calculator annotations stripped, ``answer`` final number
    only, or ``both``). The test split is never touched.
    """
    from datasets import load_dataset

    dataset = load_dataset(
        "openai/gsm8k", "main", split="train", revision="740312add88f781978c0658806c59bc2815b9866"
    )
    out = workdir / "gsm8k_train_demonstrations.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    rows_written = 0
    with out.open("w", encoding="utf-8") as fh:
        for row in dataset:
            if count >= max_examples:
                break
            question = str(row.get("question", "")).strip()
            answer = str(row.get("answer", "")).strip()
            if not question or not answer:
                continue
            for sft_row in format_gsm8k_rows(question, answer, fmt):
                fh.write(json.dumps(sft_row, ensure_ascii=False) + "\n")
                rows_written += 1
            count += 1
    print(f"gsm8k train demonstrations: examples={count} rows={rows_written} format={fmt}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="soren-125m-v0.1")
    ap.add_argument("--demonstrations", action="append", required=True, help="HF dataset subpath(s) to demonstrations.jsonl")
    ap.add_argument("--gsm8k-max", type=int, default=0, help="if >0, also train on this many GSM8K train-split examples")
    ap.add_argument("--gsm8k-format", choices=["full", "answer", "both"], default="full", help="GSM8K row format(s): worked solution, final number only, or both")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--workdir", default="/tmp/soren-sft")
    ap.add_argument("--upload-repo", default=os.environ.get("SOREN_UPLOAD_REPO", "eliosmernica15/soren-models"))
    ap.add_argument("--base-repo", default=os.environ.get("SOREN_BASE_REPO", ""), help="HF model repo to download --base from (default: --upload-repo); enables cross-repo lineage, e.g. base in soren-models, SFT output in soren-models-v2")
    ap.add_argument("--out-subdir", default="soren-125m-sft-v0.1")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="resolve + filter only; train nothing")
    args = ap.parse_args()

    started = time.time()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    demo_paths = download_demonstrations(args.upload_repo, args.demonstrations, workdir)
    if args.gsm8k_max > 0:
        demo_paths.append(download_gsm8k(workdir, max_examples=args.gsm8k_max, fmt=args.gsm8k_format))
    eval_prompts = load_eval_prompts()
    rows, stats = load_usable(demo_paths, eval_prompts=eval_prompts or None)
    print(f"eval decontamination: {len(eval_prompts)} held-out prompts excluded", flush=True)
    print(f"demonstrations: {json.dumps(stats)}", flush=True)
    if not rows:
        print("ERROR: no usable complete-answer demonstrations", flush=True)
        return 2
    if args.dry_run:
        print(f"[dry-run] usable={len(rows)} teachers={stats['teachers']}")
        return 0

    import torch
    from tokenizers import Tokenizer

    from ml.models.loader import load_any_checkpoint, save_safetensors_checkpoint
    from ml.post_training.sft import build_sft_batch, masked_cross_entropy

    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    base_dir = download_base(str(args.base_repo or args.upload_repo), args.base, workdir)
    model, state, config = load_any_checkpoint(base_dir, device="cpu")
    tokenizer = Tokenizer.from_file(str(base_dir / "tokenizer.json"))
    actual_vocab = tokenizer.get_vocab_size()
    if actual_vocab != int(getattr(config, "vocab_size", 0)):
        print(f"ERROR: tokenizer vocab {actual_vocab} != config vocab {config.vocab_size}", flush=True)
        return 2
    max_length = min(args.max_length, int(getattr(config, "context_length", args.max_length)) or args.max_length)
    print(f"base params={sum(p.numel() for p in model.parameters()):,} vocab={actual_vocab} max_length={max_length}", flush=True)

    batches = []
    skipped = 0
    for row in rows:
        messages = [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["answer"]},
        ]
        try:
            batches.append(build_sft_batch(messages, tokenizer, max_length=max_length))
        except ValueError:
            skipped += 1
    print(f"sft batches={len(batches)} skipped={skipped}", flush=True)
    if not batches:
        print("ERROR: no trainable SFT batches", flush=True)
        return 2

    if not args.no_upload and not os.environ.get("HF_TOKEN"):
        print("ERROR: HF_TOKEN secret required for upload; refusing to train", flush=True)
        return 3

    out_dir = workdir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_sha = _sha256(base_dir / "tokenizer.json")
    prior_meta = json.loads((base_dir / "metadata.json").read_text(encoding="utf-8"))

    def save_and_upload(*, epoch_label: int, include_optimizer: bool) -> None:
        """Write a complete checkpoint (manifest excludes itself) and upload it.

        Called after every epoch (without the optimizer state, to keep the
        upload small) and once at the end with the optimizer, so a runner
        timeout still leaves a usable, evaluable checkpoint on the Hub.
        """
        metadata = {
            "architecture_version": str(getattr(config, "architecture_version", "veyra-007")),
            "model_id": args.out_subdir,
            "base_model": args.base,
            "config": config.to_dict(),
            "vocab_size": actual_vocab,
            "actual_vocab": actual_vocab,
            "tokenizer_sha256": tok_sha,
            "revision": str(prior_meta.get("revision", "")),
            "training": {
                "stage": "sft",
                "source": "teacher demonstrations (complete final answers only) + GSM8K train, training-time only",
                "demonstration_stats": stats,
                "epochs": args.epochs,
                "epoch_completed": epoch_label,
                "periodic_checkpoint": not include_optimizer,
                "lr": args.lr,
                "max_length": max_length,
                "gsm8k_format": args.gsm8k_format,
                "final_loss": losses[-1] if losses else None,
                "mean_loss_last_epoch": (
                    sum(losses[-len(batches):]) / len(batches) if batches and losses else None
                ),
                "wall_time_s": round(time.time() - started, 1),
                "base_checkpoint": args.base,
                "corpus_source": (prior_meta.get("training") or {}).get("corpus_source"),
                "corpus_cursor_records": (prior_meta.get("training") or {}).get("corpus_cursor_records"),
            },
        }
        save_safetensors_checkpoint(out_dir, model, metadata, overwrite=True)
        shutil.copy2(base_dir / "tokenizer.json", out_dir / "tokenizer.json")
        shutil.copy2(base_dir / "tokenizer_config.json", out_dir / "tokenizer_config.json")
        for name in ("NOTICE", "data-attribution.txt"):
            src = base_dir / name
            if src.is_file():
                shutil.copy2(src, out_dir / name)
        if include_optimizer:
            torch.save(opt.state_dict(), out_dir / "optimizer.pt")
        elif (out_dir / "optimizer.pt").is_file():
            (out_dir / "optimizer.pt").unlink()
        (out_dir / "training_history.json").write_text(
            json.dumps({"stage": "sft", "losses": losses, "final_loss": losses[-1] if losses else None,
                        "demonstration_stats": stats, "epochs": args.epochs,
                        "epoch_completed": epoch_label}, indent=2),
            encoding="utf-8",
        )
        manifest = {
            p.relative_to(out_dir).as_posix(): {"sha256": _sha256(p), "bytes": p.stat().st_size}
            for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name != "manifest.json"
        }
        (out_dir / "manifest.json").write_text(json.dumps({"files": manifest}, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({"out_dir": str(out_dir), "epoch_completed": epoch_label,
                          "files": sorted(manifest), "final_loss": losses[-1] if losses else None}), flush=True)
        if not args.no_upload:
            # Manifest last: atomic commit marker (WP70; see free_remote_train).
            ordered = sorted(
                (p for p in out_dir.rglob("*") if p.is_file()),
                key=lambda p: (p.name == "manifest.json", p.as_posix()),
            )
            for path in ordered:
                if path.is_file():
                    rel = path.relative_to(out_dir).as_posix()
                    _upload_with_retries(
                        ["hf", "upload", args.upload_repo, str(path), f"{args.out_subdir}/{rel}",
                         "--repo-type", "model",
                         "--commit-message", f"Soren SFT {args.out_subdir} epoch {epoch_label} (WP54)"],
                        env=_upload_env(),
                    )
                    print(f"uploaded {args.out_subdir}/{rel} (epoch {epoch_label})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(42)
    model.train()
    losses: list[float] = []
    for epoch in range(args.epochs):
        order = list(range(len(batches)))
        rng.shuffle(order)
        for position, idx in enumerate(order):
            batch = batches[idx]
            # Trim trailing causal padding: pad tokens sit after every real
            # token, so removing them changes no real-token logits/loss but
            # avoids computing over 512 positions for a ~150-token example.
            length = int(batch.attention_mask.sum().item())
            out = model(batch.input_ids[:length].unsqueeze(0), return_dict=True)
            loss = masked_cross_entropy(out.logits, batch.labels[:length].unsqueeze(0))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            if (position + 1) % 100 == 0:
                print(f"epoch {epoch+1}/{args.epochs} step {position+1}/{len(batches)} "
                      f"loss={losses[-1]:.4f} elapsed={time.time()-started:.0f}s", flush=True)
        print(f"epoch {epoch+1}/{args.epochs} mean_loss={sum(losses[-len(batches):])/len(batches):.4f}", flush=True)
        if epoch + 1 < args.epochs:
            save_and_upload(epoch_label=epoch + 1, include_optimizer=False)

    save_and_upload(epoch_label=args.epochs, include_optimizer=True)
    print(f"DONE wall_time_s={time.time()-started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
