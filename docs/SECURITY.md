# Veyra Labs Security Architecture & Hardening Report

## 1. Core Security Invariants

1. **Human-Gated Execution**: `agent/core/config.py::AGENT_AUTONOMOUS_EXECUTION = False` is strictly enforced across `AgentLoop`, `RealFileTools`, `TypedToolRouter`, and `VeyraCodeAnalyzer`.
2. **Cryptographic Human Approvals (`agent/core/approval_system.py`)**:
   - `ApprovalTokenAuthority` issues HMAC-SHA256 tokens bound to `(action_id, principal, binding_hash, issued_at, expires_at, nonce)` with single-use replay protection.
   - Disallowed self-principals (`agent`, `self`, `assistant`, `model`, `veyra`, `auto`, `llm`) are deterministically rejected.
3. **Symlink-Safe Canonical Workspace Sandbox (`agent/core/workspace_sandbox.py`)**:
   - `_check_unresolved_symlink_chain()` inspects every path component via `lstat` **before** `.resolve()`, preventing symlink/junction escape outside workspace roots, paired with `O_NOFOLLOW` race-minimized reads.
4. **Structured Shell-Free Terminal Enforcer (`agent/core/terminal_security.py`)**:
   - Commands execute exclusively as structured `argv` lists with `shell=False` against fixed executable allowlists and scrubbed environments; shell metacharacters, interpreter `-c`/`-e` inline code flags, and `git -c` config overrides are blocked.
5. **Immutable Safeguards & Tamper-Evident Audit Chain (`safeguard_protection.py`, `audit_crypto.py`, `memory_layers.py`)**:
   - Critical security configs are frozen via `__setattr__` guards and verified by SHA-256 file integrity hashes.
   - Audit logs and Layer-6 `execution_audit` memory use SHA-256 + HMAC hash chaining.
6. **Hardened FastAPI Serving (`services/api/main.py`)**:
   - `Depends(verify_api_key)` + sliding-window rate limiting attached to operational endpoints.
   - Constant-time `secrets.compare_digest` Bearer token verification.
   - Request (`MAX_REQUEST_SIZE`) and response (`MAX_RESPONSE_SIZE`) bounds, thread-safe singleton model lifecycle, and `__main__` bound to `API_HOST` (`127.0.0.1` default, never hardcoded `0.0.0.0`).
7. **Safe Model & Code Execution**:
   - `ml/models/loader.py` prioritizes `.safetensors` and `torch.load(..., weights_only=True)`.
   - `ml/evaluation/coding_eval.py` executes untrusted code in an isolated `python -I` temp directory subprocess after AST import/builtin screening (replacing legacy in-process `exec()`).
   - `PromptInjectionFilter` quarantines untrusted RAG/tool outputs from instruction authority.

## 2. Adversarial Security Verification

Verified by `agent/tests/test_adversarial_security.py` and `tests/integration/test_api.py` (covering symlink escape, action-binding swap, self-approval spoofing, shell injection, safeguard mutation, audit chain tampering, resource exhaustion, and 401/429 API enforcement).
