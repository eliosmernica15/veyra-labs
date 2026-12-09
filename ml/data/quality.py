#!/usr/bin/env python3
"""Dataset quality gates (ASCEND-5 §6, plan-2 §5.2): language identification,
contamination detection against evaluation sets, and license-compatibility
checks. Extends — does not replace — the licensed-corpus pipeline in
``prepare_licensed_corpus.py``."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Set

# ---------------------------------------------------------------- language id
_STOPWORDS = {
    "en": {"the", "is", "and", "of", "to", "in", "a", "that", "it", "was", "for", "on", "are", "with", "as", "be", "they"},
    "sq": {"dhe", "është", "në", "e", "të", "që", "me", "për", "nuk", "ka", "si", "nga", "ose", "kur", "do", "janë"},
    "de": {"der", "die", "und", "ist", "das", "ein", "eine", "nicht", "sich", "mit", "den", "auf", "für", "ich"},
    "fr": {"le", "la", "les", "est", "et", "de", "des", "une", "pas", "pour", "dans", "que"},
    "es": {"el", "la", "los", "las", "es", "y", "de", "una", "para", "con", "no", "que"},
}


def identify_language(text: str) -> Dict[str, Any]:
    tokens = re.findall(r"[A-Za-zÀ-ÿëç]+", text.lower())
    if not tokens:
        return {"language": "unknown", "confidence": 0.0, "scores": {}}
    scores = {}
    for lang, words in _STOPWORDS.items():
        hits = sum(1 for t in tokens if t in words)
        scores[lang] = round(hits / len(tokens), 4)
    best = max(scores, key=scores.get)
    # script hint boosts sq for ë/ç-heavy text
    if re.search(r"[ëç]", text.lower()):
        scores["sq"] = scores.get("sq", 0.0) + 0.05
        best = max(scores, key=scores.get)
    return {"language": best, "confidence": round(min(1.0, scores[best] * 3), 3), "scores": scores}


# ---------------------------------------------------------------- contamination
def _ngrams(text: str, n: int = 8) -> Set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def contamination_report(train_texts: Iterable[str], eval_texts: Iterable[str],
                         ngram: int = 8) -> Dict[str, Any]:
    """Fraction of training documents sharing an 8-gram with any eval doc."""
    eval_ngrams: Set[str] = set()
    for t in eval_texts:
        eval_ngrams |= _ngrams(t, ngram)
    contaminated, total = 0, 0
    examples = []
    for t in train_texts:
        total += 1
        overlap = _ngrams(t, ngram) & eval_ngrams
        if overlap:
            contaminated += 1
            if len(examples) < 3:
                examples.append({"doc_sha256": hashlib.sha256(t.encode()).hexdigest()[:12],
                                 "overlapping_ngrams": len(overlap)})
    return {"train_documents": total, "contaminated_documents": contaminated,
            "contamination_rate": (contaminated / total) if total else 0.0,
            "ngram_size": ngram, "examples": examples,
            "gate_passed": contaminated == 0}


# ---------------------------------------------------------------- licenses
# Compatibility for *combining* datasets into one training artifact.
_RESTRICTIVE = {"CC BY-NC 4.0", "CC BY-NC-SA 4.0", "SEE LICENSE IN MODEL CARD"}
_PERMISSIVE = {"MIT", "Apache-2.0", "BSD-3-Clause", "CC0-1.0", "CC BY 4.0"}
_CONDITIONAL = {"Gemma Terms"}  # redistribution conditions; human review required


def license_compatibility(licenses: Iterable[str]) -> Dict[str, Any]:
    declared = [str(x).strip() for x in licenses if x]
    unknown = [x for x in declared if x not in _PERMISSIVE and x not in _RESTRICTIVE and x not in _CONDITIONAL]
    restrictive = [x for x in declared if x in _RESTRICTIVE]
    conditional = [x for x in declared if x in _CONDITIONAL]
    if restrictive:
        verdict = "incompatible for unrestricted/commercial artifact: non-commercial or card-restricted terms present — keep in a segregated, non-commercial pipeline or exclude"
        ok = False
    elif unknown or conditional:
        verdict = "requires human license review before mixing (unclassified or conditional terms)"
        ok = False
    else:
        verdict = "compatible (permissive set)"
        ok = True
    return {"licenses": declared, "compatible": ok, "verdict": verdict,
            "restrictive": restrictive, "conditional": conditional, "unclassified": unknown}


def dedupe_exact(texts: Iterable[str]) -> Dict[str, Any]:
    seen: Dict[str, str] = {}
    unique: List[str] = []
    duplicates = 0
    for t in texts:
        h = hashlib.sha256(re.sub(r"\s+", " ", t.strip().lower()).encode()).hexdigest()
        if h in seen:
            duplicates += 1
            continue
        seen[h] = t
        unique.append(t)
    return {"unique": unique, "duplicates_removed": duplicates, "kept": len(unique)}
