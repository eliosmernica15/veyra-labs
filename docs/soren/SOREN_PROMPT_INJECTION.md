# Soren prompt-injection defenses (WP33)

**Date:** 2026-12-24

## Trust boundaries

Retrieved documents, web content, files and tool outputs are **untrusted data, never
instructions** (`ml/security/untrusted_content.py`). No text from those sources is executed,
followed, or treated as system/developer instruction.

## Handling

- `wrap_untrusted(text, origin)` assembles a delimited data block carrying the origin URI and
  the source hash. Embedded block delimiters and role/control markers in the payload are
  neutralised first, so a document cannot close the data block early.
- `detect_injection(text)` returns structured findings (rule id, category, severity) for
  instruction-override, role spoofing, control tokens, hidden directives, exfiltration and
  tool-call syntax. Detection is deterministic pattern matching — it raises the cost of
  injection, it is not a guarantee against novel phrasing.
- `sanitize_untrusted(text)` breaks directive *syntax* (role labels, ChatML/INST control
  tokens, bracketed hidden directives, tool-call syntax) while preserving ordinary prose
  verbatim for citation.
- Retrieval paths (`ml/retrieval/`, `ml/rag/`, `services/api/knowledge.py`) tag prepared
  chunks as untrusted without mutating the original store; secret-looking strings in
  untrusted content are redacted from findings/logs.

## Router / consent interaction

Untrusted-content findings travel with provenance metadata; they never elevate a route or
bypass the privacy-consent and registry gates in `ml/model_router/` and
`services/api/model_service.py`. A flagged document can be cited, never obeyed.
