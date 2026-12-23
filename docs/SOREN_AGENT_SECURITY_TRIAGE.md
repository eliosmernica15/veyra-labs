# WP28 - agent approval / terminal-security triage

**Date:** 2026-12-24
**Branch:** `feature/soren-wp28-agent-auth`

## Fixed

- `agent/core/terminal_security.py`:
  - POSIX interpreter names (`python3.12`, `python3`, ...) are normalised to the `python` allowlist entry.
  - `python -c` inline execution is explicitly denied (flag removed from the allowlist and checked before run).
  - Secret files (`.env`, `id_rsa`, `.pem`, `.key`, ...) and paths resolving outside the workspace are
    blocked for every allowlisted command, on POSIX as well as Windows.
  - `cat` no longer exposes system directories (`/etc/`, `/usr/`, ...).
- `agent/core/loop.py`: restored the legacy `permissions` attribute alias; `authorize_action()` accepts the
  historical `approval` / `approved_by` keyword arguments but **never** treats a bare boolean or a
  caller-supplied principal as authorization. It returns an explicit `{"status": "denied"}` result, and it
  raises `RuntimeError` if `AGENT_AUTONOMOUS_EXECUTION` is ever True. External receipt/HMAC-token
  verification remains the only authorization path.

## Results (local, pinned venv, Windows)

| Suite | Before | After |
|---|---|---|
| `agent/tests` + `test_ascend6_orchestration_security.py` + `test_ascend5_security.py` | 12 failed | 6 failed, 146 passed |

The 3 Linux-only terminal-security failures (`test_adversarial_security` dash-c test, `test_real_execution`
x3, `tests/unit/test_security.py` safe-command) that appeared only on the Ubuntu runner are addressed by the
POSIX changes above (they cannot be executed locally on Windows; verified by code review + CI).

## Remaining failures = documented design conflicts (NOT weakened to pass)

| Test | Why it fails | Decision |
|---|---|---|
| `test_ascend6_orchestration_security.py::test_agent_loop_checks_read_binding_before_real_access` | old design calls `authorize_action(approval=True, approved_by="human")` and expects `authorized`; current design requires a verified external approval receipt or signed HMAC token | keep the stronger invariant |
| `test_ascend6_orchestration_security.py::test_restricted_agent_cannot_create_even_with_approval` | same boolean-approval API | keep the stronger invariant |
| `agent/tests/test_adversarial_security.py::test_strict_hmac_token_required_and_bound_to_exact_action` | re-requests a consumed action id to test nonce replay, while another security test requires re-request of an existing id to raise `ValueError` | ids are single-use; both cannot hold |
| 2 x `TestAdversarialSymlinkAndSandbox::test_symlink_*` | need Windows `SeCreateSymbolicLink` privilege | environment limitation |
| `test_ascend5_security.py::test_studio_does_not_programmatically_authorize_on_load` | pre-existing studio source check | not changed |

**Security posture after WP28:** `AGENT_AUTONOMOUS_EXECUTION` remains False and is enforced in both
`authorize_action` and `execute_action`; no bare boolean/principal path can authorize; terminal allowlist
is tighter than before.
