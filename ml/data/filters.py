#!/usr/bin/env python3
"""Data quality, PII redaction, language identification, corruption & contamination filters."""
from __future__ import annotations

import collections
import hashlib
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Set, Tuple


EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IPV4_PRIVATE_OR_PUBLIC_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b")
CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")

STOPWORD_LEXICONS: Dict[str, Set[str]] = {
    "en": {"the", "and", "of", "to", "in", "is", "that", "for", "with", "as", "on", "by", "from"},
    "es": {"el", "la", "de", "que", "en", "los", "del", "las", "por", "un", "para", "con", "una"},
    "fr": {"le", "la", "les", "de", "des", "en", "un", "une", "du", "dans", "pour", "que", "est"},
    "de": {"der", "die", "das", "und", "in", "den", "von", "zu", "mit", "sich", "auf", "ist", "nicht"},
    "sq": {"dhe", "në", "të", "për", "nga", "me", "është", "një", "ose", "kur", "këtë"},
}


def scan_and_redact_pii(text: str, redact: bool = True) -> Tuple[str, Dict[str, int]]:
    """Detect and optionally redact emails, SSNs, phone numbers, payment cards, and API keys."""
    counts: Dict[str, int] = {}
    patterns = [
        ("email", EMAIL_RE, "[PII_EMAIL]"),
        ("ssn", SSN_RE, "[PII_SSN]"),
        ("phone", PHONE_RE, "[PII_PHONE]"),
        ("api_key", API_KEY_RE, "[PII_SECRET_KEY]"),
    ]
    out = text
    for label, regex, token in patterns:
        matches = regex.findall(out)
        if matches:
            counts[label] = len(matches)
            if redact:
                out = regex.sub(token, out)

    # Luhn-validated credit card detection
    card_hits = 0
    def _replace_card(match: re.Match) -> str:
        nonlocal card_hits
        digits = [int(c) for c in match.group(0) if c.isdigit()]
        if 13 <= len(digits) <= 16 and _luhn_valid(digits):
            card_hits += 1
            return "[PII_CARD]" if redact else match.group(0)
        return match.group(0)

    out = CREDIT_CARD_RE.sub(_replace_card, out)
    if card_hits:
        counts["credit_card"] = card_hits
    return out, counts


def _luhn_valid(digits: List[int]) -> bool:
    if len(set(digits)) == 1:
        return False
    total = 0
    parity = len(digits) % 2
    for idx, d in enumerate(digits):
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def detect_corruption(text: str) -> Dict[str, Any]:
    """Detect Unicode replacement characters, NUL bytes, control chars, or abnormal symbol entropy."""
    if not text or not text.strip():
        return {"corrupted": True, "reason": "empty_document"}
    if "\ufffd" in text or "\x00" in text:
        return {"corrupted": True, "reason": "unicode_replacement_or_nul_byte"}
    ctrl_count = sum(1 for ch in text if unicodedata.category(ch) == "Cc" and ch not in ("\n", "\t", "\r"))
    if ctrl_count > 0:
        return {"corrupted": True, "reason": f"control_characters:{ctrl_count}"}
    alnum = sum(1 for ch in text if ch.isalnum() or ch.isspace())
    if len(text) > 50 and (alnum / len(text)) < 0.45:
        return {"corrupted": True, "reason": "excessive_non_alphanumeric_noise"}
    return {"corrupted": False, "reason": None}


def identify_language(text: str) -> Dict[str, Any]:
    """Lightweight deterministic script + stopword-distribution language identifier."""
    scripts: collections.Counter[str] = collections.Counter()
    for ch in text:
        if ch.isalpha():
            scripts[unicodedata.name(ch, "UNKNOWN").split(" ", 1)[0]] += 1
    total_alpha = sum(scripts.values())
    if total_alpha == 0:
        # Likely pure code/math symbols
        return {"language": "code_or_symbolic", "confidence": 0.8, "dominant_script": "SYMBOLIC"}

    dominant_script, script_count = scripts.most_common(1)[0]
    if dominant_script == "CYRILLIC":
        return {"language": "cyrillic", "confidence": round(script_count / total_alpha, 3), "dominant_script": dominant_script}
    if dominant_script in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "ARABIC", "GREEK"):
        return {"language": dominant_script.lower(), "confidence": round(script_count / total_alpha, 3), "dominant_script": dominant_script}

    words = re.findall(r"[^\W\d_]+", text.casefold())
    if not words:
        return {"language": "code_or_symbolic", "confidence": 0.7, "dominant_script": dominant_script}

    word_set = collections.Counter(words)
    scores: Dict[str, float] = {}
    for lang, lex in STOPWORD_LEXICONS.items():
        hits = sum(word_set[w] for w in lex)
        scores[lang] = hits / len(words)

    best_lang = max(scores, key=scores.get)
    best_score = scores[best_lang]
    # Code heuristic: structural syntax lines (def/class/import/fn/struct/const) + indentation/braces
    code_hits = sum(
        word_set[w]
        for w in ("def", "return", "import", "class", "function", "const", "struct", "fn", "elif", "isinstance", "self", "torch")
    )
    syntax_lines = sum(
        1
        for ln in text.splitlines()
        if ln.lstrip().startswith(("def ", "class ", "import ", "from ", "return ", "async def ", "pub fn ", "export "))
    )
    if syntax_lines >= 2 or (code_hits / len(words)) > max(best_score, 0.03):
        return {"language": "code", "confidence": min(0.99, round(max(0.75, code_hits / len(words) * 5), 3)), "dominant_script": dominant_script}
    if best_score < 0.015:
        return {"language": "en", "confidence": 0.5, "dominant_script": dominant_script}
    return {"language": best_lang, "confidence": min(0.99, round(best_score * 4.0, 3)), "dominant_script": dominant_script}


def compute_ngram_hashes(text: str, n: int = 8) -> Set[str]:
    """Compute normalized n-gram SHA-256 hashes for held-out benchmark contamination detection."""
    tokens = re.findall(r"\w+", text.casefold())
    if len(tokens) < n:
        if not tokens:
            return set()
        return {hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()[:16]}
    return {
        hashlib.sha256(" ".join(tokens[i:i + n]).encode("utf-8")).hexdigest()[:16]
        for i in range(len(tokens) - n + 1)
    }


def detect_benchmark_contamination(
    train_texts: Iterable[str],
    eval_texts: Iterable[str],
    ngram_size: int = 8,
) -> Dict[str, Any]:
    """Check whether any n-gram spans from held-out evaluation appear in training documents."""
    eval_list = list(eval_texts)
    eval_ngrams: Set[str] = set()
    eval_exact: Set[str] = set()
    for et in eval_list:
        norm = " ".join(et.split()).casefold()
        if norm:
            eval_exact.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        eval_ngrams.update(compute_ngram_hashes(et, n=ngram_size))

    contaminated_docs: List[int] = []
    exact_matches = 0
    ngram_overlaps = 0

    for idx, tt in enumerate(train_texts):
        norm = " ".join(tt.split()).casefold()
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        t_ngrams = compute_ngram_hashes(tt, n=ngram_size)
        overlap = t_ngrams & eval_ngrams
        if h in eval_exact:
            exact_matches += 1
            contaminated_docs.append(idx)
        elif overlap:
            ngram_overlaps += len(overlap)
            contaminated_docs.append(idx)

    return {
        "clean": len(contaminated_docs) == 0,
        "contaminated_train_doc_indices": contaminated_docs,
        "exact_document_overlaps": exact_matches,
        "ngram_span_overlaps": ngram_overlaps,
        "ngram_size": ngram_size,
    }
