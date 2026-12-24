#!/usr/bin/env python3
"""Modular multi-domain dataset registry, sequence packer, and mixture sampler for Veyra pretraining."""
from __future__ import annotations

import collections
from dataclasses import asdict, dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
from tokenizers import Tokenizer

from ml.data.filters import (
    detect_benchmark_contamination,
    detect_corruption,
    identify_language,
    scan_and_redact_pii,
)
from ml.data.serialization import load_dataset, save_dataset
from ml.path_utils import portable_path_string, resolve_portable_path


VALID_DOMAINS = frozenset({
    "general_language",
    "code",
    "mathematics",
    "science",
    "reasoning",
    "multilingual",
    "instruction_tuning",
    "preference_training",
})

PERMITTED_LICENSES = frozenset({
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "PSF-2.0",
    "MIT",
    "Apache-2.0",
    "BSD-3-Clause",
    "0BSD",
    "Public-Domain",
})


@dataclass
class SourceDocumentRecord:
    doc_id: str
    domain: str
    title: str
    text: str
    origin: str
    source_url: str
    license: str
    rights_verified: bool
    acquisition_method: str
    acquisition_date: str
    attribution: str
    dataset_version: str


@dataclass
class DomainCorpusEntry:
    corpus_id: str
    domain: str
    version: str
    license: str
    rights_verified: bool
    train_path: str
    val_path: str
    test_path: str
    document_count: int
    token_count: int
    unique_token_count: int
    language_distribution: Dict[str, int]
    pii_redactions: Dict[str, int]
    content_sha256: str
    sampling_weight: float = 1.0


def pack_causal_sequences(
    token_streams: Sequence[Sequence[int]],
    context_length: int,
    eos_token_id: int,
    pad_token_id: int,
    ignore_index: int = -1,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Pack variable-length tokenized documents with EOS separators into dense causal sequences of length `context_length`."""
    flat_tokens: List[int] = []
    for seq in token_streams:
        if not seq:
            continue
        flat_tokens.extend(seq)
        if flat_tokens[-1] != eos_token_id:
            flat_tokens.append(eos_token_id)

    samples: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if len(flat_tokens) < 2:
        return samples

    for offset in range(0, len(flat_tokens) - 1, context_length):
        window = flat_tokens[offset:offset + context_length + 1]
        if len(window) < 2:
            continue
        x = list(window[:-1])
        y = list(window[1:])
        pad_len = context_length - len(x)
        if pad_len > 0:
            x.extend([pad_token_id] * pad_len)
            y.extend([ignore_index] * pad_len)
        samples.append((torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)))
    return samples


class ModularCorpusRegistry:
    """Registry managing domain-specific licensed corpora, provenance validation, mixture sampling, and dataset reports."""

    def __init__(self, registry_path: Path = Path("datasets/corpus_registry.json")):
        self.registry_path = registry_path
        self.corpora: Dict[str, DomainCorpusEntry] = {}
        if self.registry_path.is_file():
            self._load()

    def _load(self) -> None:
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        for cid, item in raw.get("corpora", {}).items():
            self.corpora[cid] = DomainCorpusEntry(**item)

    def save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "registry_version": "1.0",
            "corpora": {cid: asdict(entry) for cid, entry in sorted(self.corpora.items())},
        }
        self.registry_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def ingest_domain_corpus(
        self,
        corpus_id: str,
        domain: str,
        documents: Sequence[SourceDocumentRecord],
        tokenizer_path: Path,
        output_dir: Path,
        *,
        context_length: int = 256,
        seed: int = 42,
        val_fraction: float = 0.15,
        test_fraction: float = 0.15,
        held_out_benchmark_texts: Optional[Sequence[str]] = None,
        sampling_weight: float = 1.0,
    ) -> Tuple[DomainCorpusEntry, Dict[str, Any]]:
        """Validate licenses, scrub PII, filter corruption, deduplicate, check contamination, split disjointly, and pack sequences."""
        if domain not in VALID_DOMAINS:
            raise ValueError(f"Unsupported domain {domain!r}; must be in {sorted(VALID_DOMAINS)}")
        if output_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing corpus directory: {output_dir}")

        tok_file = resolve_portable_path(tokenizer_path)
        tokenizer = Tokenizer.from_file(str(tok_file))
        tok_sha256 = hashlib.sha256(tok_file.read_bytes()).hexdigest()
        eos_id = tokenizer.token_to_id("</s>")
        pad_id = tokenizer.token_to_id("<pad>")
        if eos_id is None or pad_id is None:
            raise ValueError("Tokenizer must define </s> and <pad>")

        accepted_docs: List[Dict[str, Any]] = []
        seen_hashes: Set[str] = set()
        excluded: List[Dict[str, Any]] = []
        total_pii: collections.Counter[str] = collections.Counter()
        lang_dist: collections.Counter[str] = collections.Counter()

        for rec in documents:
            if not rec.rights_verified:
                raise ValueError(f"Document {rec.doc_id!r} lacks rights_verified=True")
            if rec.license not in PERMITTED_LICENSES:
                raise ValueError(f"Document {rec.doc_id!r} uses unapproved license {rec.license!r}")
            date.fromisoformat(rec.acquisition_date)

            corrupt = detect_corruption(rec.text)
            if corrupt["corrupted"]:
                excluded.append({"doc_id": rec.doc_id, "reason": corrupt["reason"]})
                continue

            cleaned_text, pii_counts = scan_and_redact_pii(rec.text, redact=True)
            total_pii.update(pii_counts)
            norm_key = " ".join(cleaned_text.split()).casefold()
            content_hash = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()
            if content_hash in seen_hashes:
                excluded.append({"doc_id": rec.doc_id, "reason": "exact_duplicate"})
                continue

            words = norm_key.split()
            if len(words) < 12:
                excluded.append({"doc_id": rec.doc_id, "reason": "too_short"})
                continue

            lang_info = identify_language(cleaned_text)
            lang_dist[lang_info["language"]] += 1
            seen_hashes.add(content_hash)

            accepted_docs.append({
                "doc_id": rec.doc_id,
                "domain": domain,
                "title": rec.title,
                "text": cleaned_text,
                "origin": rec.origin,
                "source_url": rec.source_url,
                "license": rec.license,
                "rights_verified": True,
                "acquisition_method": rec.acquisition_method,
                "acquisition_date": rec.acquisition_date,
                "attribution": rec.attribution,
                "dataset_version": rec.dataset_version,
                "language": lang_info["language"],
                "normalized_content_sha256": content_hash,
            })

        if len(accepted_docs) < 3:
            raise ValueError(f"Need at least 3 accepted unique documents for disjoint splits, got {len(accepted_docs)}")

        rng = random.Random(seed)
        shuffled = list(accepted_docs)
        rng.shuffle(shuffled)
        n_test = max(1, round(len(shuffled) * test_fraction))
        n_val = max(1, round(len(shuffled) * val_fraction))
        if n_test + n_val >= len(shuffled):
            n_test = 1
            n_val = 1
        split_docs = {
            "train": shuffled[:len(shuffled) - n_val - n_test],
            "val": shuffled[len(shuffled) - n_val - n_test:len(shuffled) - n_test],
            "test": shuffled[len(shuffled) - n_test:],
        }

        # Verify zero contamination between train and val/test + external held-out benchmarks
        eval_pool = [d["text"] for d in split_docs["val"]] + [d["text"] for d in split_docs["test"]]
        if held_out_benchmark_texts:
            eval_pool.extend(held_out_benchmark_texts)
            ext_contam = detect_benchmark_contamination([d["text"] for d in split_docs["train"]], held_out_benchmark_texts, ngram_size=8)
            if not ext_contam["clean"]:
                raise ValueError(f"Benchmark contamination detected against held-out benchmark suite: {ext_contam}")
        contam_report = detect_benchmark_contamination([d["text"] for d in split_docs["train"]], eval_pool, ngram_size=12)
        if contam_report["exact_document_overlaps"] > 0:
            raise ValueError("Contamination detected: exact overlap between train and held-out splits!")

        output_dir.mkdir(parents=True, exist_ok=False)
        all_token_ids: Set[int] = set()
        total_tokens = 0
        split_paths: Dict[str, str] = {}
        split_digests: Dict[str, str] = {}

        for split_name, docs in split_docs.items():
            encoded_streams = [tokenizer.encode(d["text"], add_special_tokens=False).ids for d in docs]
            for s in encoded_streams:
                all_token_ids.update(s)
                total_tokens += len(s) + 1
            samples = pack_causal_sequences(encoded_streams, context_length, eos_id, pad_id)
            if not samples:
                raise ValueError(f"Split {split_name} produced 0 packed sequences")
            payload = {
                "samples": samples,
                "corpus_id": corpus_id,
                "domain": domain,
                "dataset_version": docs[0]["dataset_version"],
                "split": split_name,
                "held_out": split_name != "train",
                "context_length": context_length,
                "vocab_size": tokenizer.get_vocab_size(),
                "tokenizer_path": portable_path_string(tok_file),
                "tokenizer_sha256": tok_sha256,
                # Each split gets its own content-addressed manifest so held-out
                # evaluation cannot be confused with the training split (while
                # reusing the exact same split as evaluation still fails the guard).
                "manifest_sha256": hashlib.sha256(json.dumps({
                    "corpus_id": corpus_id,
                    "split": split_name,
                    "tokenizer_sha256": tok_sha256,
                    "documents": [d["normalized_content_sha256"] for d in docs],
                }, sort_keys=True).encode("utf-8")).hexdigest(),
                "documents": [{k: v for k, v in d.items() if k != "text"} for d in docs],
                "token_count": sum(len(s) + 1 for s in encoded_streams),
                "supervised_token_count": sum(int((y != -1).sum().item()) for _, y in samples),
            }
            out_file = output_dir / f"{split_name}.pt"
            save_dataset(payload, out_file, exclusive=True)
            split_paths[split_name] = portable_path_string(out_file)
            split_digests[split_name] = hashlib.sha256(out_file.read_bytes()).hexdigest()

        overall_digest = hashlib.sha256(json.dumps(split_digests, sort_keys=True).encode("utf-8")).hexdigest()
        entry = DomainCorpusEntry(
            corpus_id=corpus_id,
            domain=domain,
            version=accepted_docs[0]["dataset_version"],
            license=accepted_docs[0]["license"],
            rights_verified=True,
            train_path=split_paths["train"],
            val_path=split_paths["val"],
            test_path=split_paths["test"],
            document_count=len(accepted_docs),
            token_count=total_tokens,
            unique_token_count=len(all_token_ids),
            language_distribution=dict(lang_dist),
            pii_redactions=dict(total_pii),
            content_sha256=overall_digest,
            sampling_weight=sampling_weight,
        )
        self.corpora[corpus_id] = entry
        self.save()

        report = {
            "corpus_id": corpus_id,
            "domain": domain,
            "accepted_documents": len(accepted_docs),
            "excluded_documents": excluded,
            "split_counts": {k: len(v) for k, v in split_docs.items()},
            "total_tokens": total_tokens,
            "unique_tokens": len(all_token_ids),
            "language_distribution": dict(lang_dist),
            "pii_redactions": dict(total_pii),
            "contamination_check": contam_report,
            "split_digests": split_digests,
        }
        (output_dir / "dataset_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return entry, report

    def build_mixture_dataset(
        self,
        mixture_weights: Dict[str, float],
        split: str = "train",
        total_samples: Optional[int] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Sample a reproducible multi-domain dataset mixture without duplicating small splits excessively."""
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val, or test")
        active = {cid: w for cid, w in mixture_weights.items() if w > 0}
        if not active:
            raise ValueError("mixture_weights must contain at least one positive weight")

        weight_sum = sum(active.values())
        normalized_weights = {cid: w / weight_sum for cid, w in active.items()}

        loaded_pools: Dict[str, Dict[str, Any]] = {}
        reference_tok_sha: Optional[str] = None
        reference_ctx: Optional[int] = None
        reference_vocab: Optional[int] = None
        all_docs: List[Dict[str, Any]] = []

        for cid in active:
            if cid not in self.corpora:
                raise KeyError(f"Corpus {cid!r} is not registered")
            entry = self.corpora[cid]
            split_path = resolve_portable_path(getattr(entry, f"{split}_path"))
            data = load_dataset(split_path)
            if reference_tok_sha is None:
                reference_tok_sha = data["tokenizer_sha256"]
                reference_ctx = data["context_length"]
                reference_vocab = data["vocab_size"]
                ref_tok_path = data["tokenizer_path"]
            else:
                if data["tokenizer_sha256"] != reference_tok_sha or data["context_length"] != reference_ctx:
                    raise ValueError(f"Corpus {cid!r} has incompatible tokenizer or context_length for mixture")
            loaded_pools[cid] = data
            all_docs.extend(data.get("documents", []))

        max_available = sum(len(d["samples"]) for d in loaded_pools.values())
        target_n = min(total_samples, max_available) if total_samples is not None else max_available

        rng = random.Random(seed)
        mixed_samples: List[Tuple[torch.Tensor, torch.Tensor]] = []
        domain_realized_counts: Dict[str, int] = {}

        for cid, frac in normalized_weights.items():
            pool = list(loaded_pools[cid]["samples"])
            rng.shuffle(pool)
            k = min(len(pool), max(1, round(target_n * frac)))
            chosen = pool[:k]
            mixed_samples.extend(chosen)
            domain_realized_counts[cid] = len(chosen)

        rng.shuffle(mixed_samples)
        return {
            "samples": mixed_samples,
            "split": split,
            "held_out": split != "train",
            "dataset_version": "mixture-" + "-".join(f"{k}:{v:.2f}" for k, v in sorted(normalized_weights.items())),
            "mixture_weights": normalized_weights,
            "realized_sample_counts": domain_realized_counts,
            "context_length": reference_ctx,
            "vocab_size": reference_vocab,
            "tokenizer_path": ref_tok_path,
            "tokenizer_sha256": reference_tok_sha,
            "manifest_sha256": hashlib.sha256(json.dumps(normalized_weights, sort_keys=True).encode("utf-8")).hexdigest(),
            "documents": all_docs,
        }
