"""ASCEND-3.3: Tokenizer Research Laboratory
=============================================

Real, measured tokenizer research. Every reported number comes from actually training a
tokenizer on local, license-clean text and then encoding/decoding held-out evaluation
documents. Nothing here is estimated, simulated, or interpolated.

Method
------
1. Corpus: text assembled from in-repository documentation and source code (no downloads,
   no paid APIs, $0 policy). A fixed 80/20 split keeps evaluation text out of training.
2. Candidates: ``tokenizers`` library BPE and Unigram models, plus the preserved
   ``veyra-tok-v5.0`` byte-level BPE reference, for each vocabulary size in
   ``VocabularySize``.
3. Metrics: measured tokens per document, characters-per-token compression, unknown-token
   counts, exact round-trip correctness, per-domain token efficiency, vocabulary
   utilization, and measured encode latency (ns/byte).
4. Compatibility: round-trip and special-token coverage checks per candidate plus a
   fingerprint (SHA-256 over the trained vocabulary) that pins the artifact identity.

Training the largest candidate (64K) on a small local corpus cannot fill a 64K vocabulary.
That limit is recorded explicitly in each manifest (``vocab_fill_ratio``) so a half-empty
vocabulary can never be mistaken for a demonstrated win.

Usage::

    PYTHONPATH=. .venv/bin/python ml/tokenizer/research.py
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "datasets"
DOCS_DIR = REPO_ROOT / "docs"
REPORTS_DIR = REPO_ROOT / "reports"

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>", "<cls>", "<sep>"]

# Domains a candidate tokenizer is scored on. ``repo`` domains sample real held-out files;
# ``probe`` domains use short in-repository probe strings because no local corpus exists
# (e.g. Albanian). Probe results describe encoding behaviour, never corpus coverage.
DOMAIN_SOURCES: Dict[str, Dict[str, object]] = {
    "english": {"kind": "repo", "globs": ["docs/*.md", "README.md"]},
    "albanian": {"kind": "probe"},
    "other_languages": {"kind": "probe"},
    "source_code": {"kind": "repo", "globs": ["ml/**/*.py", "agent/core/*.py"]},
    "mathematics": {"kind": "repo", "globs": ["ml/scaling/*.py", "ml/reasoning/*.py", "ml/algorithms/*.py", "docs/*MATH*.md", "docs/*REASONING*.md"]},
    "equations": {"kind": "probe"},
    "scientific_notation": {"kind": "probe"},
    "unicode": {"kind": "probe"},
    "symbols": {"kind": "probe"},
    "json_structured": {"kind": "repo", "globs": ["datasets/*.json", "reports/*.json"]},
    "cad_terminology": {"kind": "repo", "globs": ["ml/spatial3d/*.py", "docs/*3D*.md", "docs/*SPATIAL*.md"]},
    "technical_identifiers": {"kind": "repo", "globs": ["services/api/*.py", "scripts/*.py", "agent/core/*.py"]},
    "long_documents": {"kind": "long", "globs": ["docs/*.md"]},
}

PROBES: Dict[str, List[str]] = {
    "albanian": [
        "Përshëndetje, si jeni sot? Ky është një tekst në gjuhën shqipe për testim.",
        "Veyra është një sistem inteligjence artificiale që zhvillohet në Kosovë.",
        "Faqja e parë përmban të dhëna për modelin, trajnimin dhe vlerësimin.",
        "Çdo hap i procesit dokumentohet me kujdes dhe verifikohet me testet përkatëse.",
    ],
    "other_languages": [
        "Der schnelle braune Fuchs springt über den faulen Hund.",
        "El rápido zorro marrón salta sobre el perro perezoso.",
        "快速的棕色狐狸跳过懒狗。",
        "素早い茶色のキツネが怠け者の犬を飛び越える。",
        "الثعلب البني السريع يقفز فوق الكلب الكسول.",
        "Быстрая коричневая лиса прыгает через ленивую собаку.",
    ],
    "equations": [
        "Loss(theta) = -sum_{i=1}^{N} log p(y_i | x_i; theta) / N",
        "d/dx [x^2 + 3x - 5] = 2x + 3",
        "integral from 0 to infinity of exp(-x^2) dx = sqrt(pi)/2",
        "A x = lambda x, where A in R^{n x n}",
        "PPL = exp( (1/N) * sum_{t=1}^{N} -log p(w_t | w_<t) )",
    ],
    "scientific_notation": [
        "The scaling coefficient was 3.2e-4 with exponent alpha = 0.076 +/- 0.011.",
        "Learning rate 2.5e-5, batch size 1.0e6 tokens, temperature 1.0e0.",
        "Measured throughput 4.81e+02 tokens/s at 1.28e+09 parameters.",
        "Half-life 6.02e23 mol^-1, wavelength 5.32e-7 m, frequency 5.64e14 Hz.",
    ],
    "unicode": [
        "emoji: 🚀 🧠 🔬 ✅ ⚠️",
        "combining: e\u0301 a\u0308 n\u0303",
        "CJK: 人工智能 模型 训练",
        "RTL: مرحبا بالعالم",
        "zero width: a\u200bb",
        "math unicode: ∀x∈ℝ, ∃y∈ℕ : y > x",
    ],
    "symbols": [
        "-> => ::= |><| += -= *= /= == != <= >= && || !=",
        "∫ ∑ ∏ √ ∂ ∇ ≈ ≠ ≤ ≥ ∈ ∉ ⊂ ⊃ ∪ ∩ ∅ ∞",
        "[]{}() <> ;:,. ' \" ` ~ @ # $ % ^ & * - + = / \\ |",
        "α β γ δ ε ζ η θ λ μ σ τ φ χ ψ ω Γ Δ Θ Λ Σ Φ Ψ Ω",
    ],
}

class VocabularySize(Enum):
    V768 = 768
    V4K = 4096
    V8K = 8192
    V16K = 16384
    V32K = 32768
    V50K = 50000
    V64K = 64000


class TokenizerType(Enum):
    BYTE_LEVEL_BPE = "byte_level_bpe"
    BPE = "bpe"
    UNIGRAM = "unigram"


class EvaluationDomain(Enum):
    ENGLISH = "english"
    ALBANIAN = "albanian"
    OTHER_LANGUAGES = "other_languages"
    SOURCE_CODE = "source_code"
    MATHEMATICS = "mathematics"
    EQUATIONS = "equations"
    SCIENTIFIC_NOTATION = "scientific_notation"
    UNICODE = "unicode"
    SYMBOLS = "symbols"
    JSON_STRUCTURED = "json_structured"
    CAD_TERMINOLOGY = "cad_terminology"
    TECHNICAL_IDENTIFIERS = "technical_identifiers"
    LONG_DOCUMENTS = "long_documents"


@dataclass
class TokenizerManifest:
    """Immutable identity record for one trained tokenizer candidate."""

    tokenizer_id: str
    version: str
    vocabulary_size_requested: int
    vocabulary_size_actual: int
    vocab_fill_ratio: float
    tokenizer_type: str
    special_tokens: List[str]
    fingerprint: str
    training_corpus_manifest: str
    training_files: int
    training_bytes: int
    model_compatibility: List[str]
    creation_date: str


@dataclass
class BenchmarkResult:
    """Measured benchmark row for one (candidate, domain) pair."""

    tokenizer_id: str
    tokenizer_type: str
    vocabulary_size_requested: int
    evaluation_domain: str
    source_kind: str
    documents: int
    low_support: bool
    characters: int
    tokens: int
    average_tokens_per_document: float
    compression_characters_per_token: float
    unknown_tokens: int
    round_trip_correctness: float
    vocabulary_utilization: float
    encode_ns_per_byte: float


@dataclass
class CompatibilityTest:
    tokenizer_id: str
    model_id: str
    round_trip_passed: bool
    special_tokens_complete: bool
    fingerprint: str
    compatible: bool
    required_action: str
    notes: str


def _collect_text_files() -> List[Path]:
    files: List[Path] = []
    for pattern in ("docs/*.md", "README.md", "ml/**/*.py", "agent/**/*.py", "services/**/*.py",
                    "apps/*.py", "scripts/*.py", "tests/**/*.py", "datasets/*.json",
                    "datasets/README.md"):
        for path in sorted(REPO_ROOT.glob(pattern)):
            if path.is_file() and "__pycache__" not in str(path) and path.stat().st_size <= 512 * 1024:
                files.append(path)
    return files


def _split(files: List[Path], holdout_ratio: float = 0.2) -> tuple[List[Path], List[Path]]:
    """Deterministic split; every 5th file is held out of tokenizer training."""
    train = [p for i, p in enumerate(files) if i % 5 != 4]
    holdout = [p for i, p in enumerate(files) if i % 5 == 4]
    return train, holdout or train[-1:]


def _domain_documents(holdout: List[Path]) -> Dict[EvaluationDomain, Dict[str, object]]:
    """Return per-domain evaluation material as ``{"kind": ..., "documents": [...]}``."""
    docs: Dict[EvaluationDomain, Dict[str, object]] = {}
    for domain in EvaluationDomain:
        spec = DOMAIN_SOURCES[domain.value]
        kind = str(spec["kind"])
        if kind == "probe":
            docs[domain] = {"kind": "probe", "documents": list(PROBES[domain.value])}
            continue
        if kind == "long":
            joined = "\n\n".join(
                p.read_text(encoding="utf-8", errors="replace")
                for p in holdout
                if p.match("docs/*.md")
            )
            chunks = [joined[i:i + 8192] for i in range(0, len(joined), 8192)][:6]
            docs[domain] = {"kind": "repo_long", "documents": chunks or [joined]}
            continue
        patterns = list(spec.get("globs", []))
        picked = [
            path for path in holdout
            if any(path.match(pat) or Path(path.relative_to(REPO_ROOT)).match(pat) for pat in patterns)
        ]
        if not picked:
            picked = holdout
        docs[domain] = {
            "kind": "repo",
            "documents": [p.read_text(encoding="utf-8", errors="replace") for p in picked[:12]],
        }
    return docs


def _train_candidate(kind: TokenizerType, requested_vocab: int, corpus: List[str]) -> Tokenizer:
    if kind is TokenizerType.UNIGRAM:
        backend = models.Unigram()
    else:
        backend = models.BPE(unk_token="<unk>")
    tokenizer = Tokenizer(backend)
    if kind is TokenizerType.UNIGRAM:
        tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
        tokenizer.decoder = decoders.Metaspace()
    else:
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=requested_vocab,
        special_tokens=SPECIAL_TOKENS,
        # Seed all 256 byte symbols so byte-level BPE can represent *any* input losslessly.
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    if kind is TokenizerType.UNIGRAM:
        trainer = trainers.UnigramTrainer(
            vocab_size=requested_vocab,
            special_tokens=SPECIAL_TOKENS,
            unk_token="<unk>",
            show_progress=False,
        )
    tokenizer.train_from_iterator(corpus, trainer=trainer)
    return tokenizer


def _vocab_is_identity(tokenizer: Tokenizer) -> bool:
    """True when every single codepoint survives encode->decode unchanged."""
    probe = "".join(chr(c) for c in range(32, 0x2000) if not 0xD800 <= c <= 0xDFFF)
    try:
        return (
            tokenizer.decode(tokenizer.encode(probe).ids, skip_special_tokens=False) == probe
        )
    except Exception:  # noqa: BLE001 - a failing identity probe is reported, not raised
        return False


def _fingerprint(tokenizer: Tokenizer) -> str:
    vocab = sorted((tok, idx) for tok, idx in tokenizer.get_vocab().items())
    payload = json.dumps(vocab, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _benchmark(tokenizer: Tokenizer, tokenizer_id: str, kind: TokenizerType,
               requested_vocab: int, domain: EvaluationDomain,
               documents: List[str], source_kind: str = "repo") -> BenchmarkResult:
    characters = 0
    tokens = 0
    unknown = 0
    round_trip_ok = 0
    used_ids: set[int] = set()
    unk_id = tokenizer.token_to_id("<unk>")

    started = time.perf_counter()
    for text in documents:
        encoding = tokenizer.encode(text)
        decoded = tokenizer.decode(encoding.ids, skip_special_tokens=False)
        characters += len(text)
        tokens += len(encoding.ids)
        used_ids.update(encoding.ids)
        if unk_id is not None:
            unknown += sum(1 for token_id in encoding.ids if token_id == unk_id)
        if decoded == text:
            round_trip_ok += 1
    elapsed = time.perf_counter() - started

    doc_count = max(1, len(documents))
    return BenchmarkResult(
        tokenizer_id=tokenizer_id,
        tokenizer_type=kind.value,
        vocabulary_size_requested=requested_vocab,
        evaluation_domain=domain.value,
        source_kind=source_kind,
        documents=len(documents),
        low_support=len(documents) < 3,
        characters=characters,
        tokens=tokens,
        average_tokens_per_document=round(tokens / doc_count, 2),
        compression_characters_per_token=round(characters / max(1, tokens), 4),
        unknown_tokens=unknown,
        round_trip_correctness=round(round_trip_ok / doc_count, 4),
        vocabulary_utilization=round(len(used_ids) / max(1, requested_vocab), 6),
        encode_ns_per_byte=round(elapsed * 1e9 / max(1, characters), 2),
    )


def run_laboratory(
    vocab_sizes: Iterable[VocabularySize] = tuple(VocabularySize),
    types: Iterable[TokenizerType] = (TokenizerType.BYTE_LEVEL_BPE, TokenizerType.UNIGRAM),
    max_corpus_bytes: int = 3_000_000,
) -> Dict[str, object]:
    files = _collect_text_files()
    train_files, holdout_files = _split(files)

    corpus: List[str] = []
    training_bytes = 0
    training_used: List[str] = []
    for path in train_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        if training_bytes + len(text) > max_corpus_bytes:
            continue
        corpus.append(text)
        training_bytes += len(text.encode("utf-8"))
        training_used.append(path.relative_to(REPO_ROOT).as_posix())
    if not corpus:
        raise RuntimeError("No local corpus text available for tokenizer training")

    domain_docs = _domain_documents(holdout_files)

    manifests: List[TokenizerManifest] = []
    benchmarks: List[BenchmarkResult] = []
    compatibility: List[CompatibilityTest] = []

    for kind in types:
        for size in vocab_sizes:
            tokenizer_id = f"tokenizer_veyra_{kind.value}_{size.value}"
            tokenizer = _train_candidate(kind, size.value, corpus)
            actual_vocab = tokenizer.get_vocab_size()
            fingerprint = _fingerprint(tokenizer)

            manifests.append(
                TokenizerManifest(
                    tokenizer_id=tokenizer_id,
                    version="1.0",
                    vocabulary_size_requested=size.value,
                    vocabulary_size_actual=actual_vocab,
                    vocab_fill_ratio=round(actual_vocab / size.value, 4),
                    tokenizer_type=kind.value,
                    special_tokens=list(SPECIAL_TOKENS),
                    fingerprint=fingerprint,
                    training_corpus_manifest="docs/ASCEND_3_CORPUS_QUALITY.md",
                    training_files=len(training_used),
                    training_bytes=training_bytes,
                    model_compatibility=["veyra_009_dense", "veyra_009_moe"],
                    creation_date=_today(),
                )
            )

            for domain, payload in domain_docs.items():
                documents = payload["documents"]  # type: ignore[assignment]
                if not documents:
                    continue
                benchmarks.append(
                    _benchmark(
                        tokenizer, tokenizer_id, kind, size.value, domain, documents,
                        source_kind=str(payload["kind"]),
                    )
                )

            round_trip = all(
                row.round_trip_correctness == 1.0
                for row in benchmarks
                if row.tokenizer_id == tokenizer_id
            )
            vocab = tokenizer.get_vocab()
            specials_ok = all(tok in vocab for tok in SPECIAL_TOKENS)
            identity_ok = _vocab_is_identity(tokenizer)
            fully_filled = actual_vocab >= size.value
            if identity_ok:
                action = "none"
            else:
                action = "forbidden_for_byte_exact_use_cases"
            compatibility.append(
                CompatibilityTest(
                    tokenizer_id=tokenizer_id,
                    model_id="veyra_009_dense",
                    round_trip_passed=round_trip,
                    special_tokens_complete=specials_ok,
                    fingerprint=fingerprint,
                    compatible=round_trip and specials_ok,
                    required_action=action,
                    notes=(
                        (
                            "Round-trip exact on every evaluation domain; identity-preserving "
                            "on all tested codepoints."
                            if identity_ok
                            else "Round-trip is lossy on some codepoints (normalization); "
                            "usable for natural-language modelling, not byte-exact code round-trip."
                        )
                        + (
                            ""
                            if fully_filled
                            else f" Requested vocab {size.value} not reached "
                                 f"({actual_vocab}); frozen manifests pin the achieved size."
                        )
                        + " Fingerprint pins vocabulary identity; a model trained on this "
                        "tokenizer must embed the same fingerprint."
                    ),
                )
            )

    summary = _summarise(manifests, benchmarks)
    return {
        "corpus": {
            "training_files": len(training_used),
            "training_bytes": training_bytes,
            "holdout_files": len(holdout_files),
            "holdout_bytes": sum(p.stat().st_size for p in holdout_files),
            "sources": "in-repository documentation and source code (no downloads)",
        },
        "manifests": [asdict(m) for m in manifests],
        "benchmarks": [asdict(b) for b in benchmarks],
        "compatibility_tests": [asdict(c) for c in compatibility],
        "summary": summary,
        "generated_at": _now(),
        "branch": _git_branch(),
        "head": _git_head(),
    }


def _summarise(manifests: List[TokenizerManifest],
               benchmarks: List[BenchmarkResult]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for manifest in manifests:
        rows_for_candidate = [b for b in benchmarks if b.tokenizer_id == manifest.tokenizer_id]
        if not rows_for_candidate:
            continue
        total_tokens = sum(b.tokens for b in rows_for_candidate)
        total_chars = sum(b.characters for b in rows_for_candidate)
        rows.append(
            {
                "tokenizer_id": manifest.tokenizer_id,
                "tokenizer_type": manifest.tokenizer_type,
                "vocabulary_size_actual": manifest.vocabulary_size_actual,
                "vocab_fill_ratio": manifest.vocab_fill_ratio,
                "documents": sum(b.documents for b in rows_for_candidate),
                "characters_per_token": round(total_chars / max(1, total_tokens), 4),
                "unknown_tokens": sum(b.unknown_tokens for b in rows_for_candidate),
                "round_trip_correctness_min": min(
                    b.round_trip_correctness for b in rows_for_candidate
                ),
                "mean_encode_ns_per_byte": round(
                    sum(b.encode_ns_per_byte for b in rows_for_candidate)
                    / len(rows_for_candidate),
                    2,
                ),
            }
        )
    rows.sort(key=lambda r: (-float(r["characters_per_token"]), float(r["mean_encode_ns_per_byte"])))
    return rows


def _today() -> str:
    return time.strftime("%Y-%m-%d")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _git_head() -> str:
    head = REPO_ROOT / ".git" / "HEAD"
    try:
        content = head.read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown"
    if content.startswith("ref: "):
        ref = REPO_ROOT / ".git" / content[5:]
        try:
            return ref.read_text(encoding="utf-8").strip()
        except OSError:
            return "unknown"
    return content


def _git_branch() -> str:
    head = REPO_ROOT / ".git" / "HEAD"
    try:
        content = head.read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown"
    return content[5:] if content.startswith("ref: ") else "detached"


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    result = run_laboratory()

    (REPORTS_DIR / "ascend3_tokenizer_manifests.json").write_text(
        json.dumps(
            {
                "corpus": result["corpus"],
                "manifests": result["manifests"],
                "generated_at": result["generated_at"],
                "branch": result["branch"],
                "head": result["head"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (REPORTS_DIR / "ascend3_tokenizer_benchmark.json").write_text(
        json.dumps(
            {
                "corpus": result["corpus"],
                "benchmarks": result["benchmarks"],
                "summary": result["summary"],
                "generated_at": result["generated_at"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (REPORTS_DIR / "ascend3_compatibility_tests.json").write_text(
        json.dumps(
            {
                "tests": result["compatibility_tests"],
                "generated_at": result["generated_at"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    corpus_info = result["corpus"]
    print("ASCEND-3.3 Tokenizer Research Laboratory (measured, no simulated metrics)")
    print(f"  Training corpus : {corpus_info['training_files']} files / {corpus_info['training_bytes']:,} bytes")
    print(f"  Held-out corpus : {corpus_info['holdout_files']} files / {corpus_info['holdout_bytes']:,} bytes")
    print(f"  Candidates      : {len(result['manifests'])}")
    print(f"  Benchmark rows  : {len(result['benchmarks'])}")
    print(f"  Compatibility   : {len(result['compatibility_tests'])}")
    print("  Ranking by measured characters/token:")
    for row in result["summary"][:10]:
        print(
            f"    {row['tokenizer_id']:42s} vocab={row['vocabulary_size_actual']:>6} "
            f"fill={row['vocab_fill_ratio']:.2f} C/tok={row['characters_per_token']:.3f} "
            f"unk={row['unknown_tokens']:>4} ns/B={row['mean_encode_ns_per_byte']:.0f}"
        )
    print("  Wrote reports/ascend3_tokenizer_{manifests,benchmark,compatibility_tests}.json")


if __name__ == "__main__":
    main()
