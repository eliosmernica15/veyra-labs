# Security Verification — ASCEND-5

Invariant: **`AGENT_AUTONOMOUS_EXECUTION = False`** (asserted by `tests/unit/test_ascend5_security.py`).

| Audit gap (ARCHITECTURE_AUDIT §4) | Status after ASCEND-5 |
|---|---|
| 1. Autonomous flag unchecked in loop | **Fixed**: blocked at `execute_action` entry with audit event |
| 2. `enforcer` vs `permissions` inconsistency | **Fixed**: single object, `self.permissions = self.enforcer` alias |
| 3. Studio programmatic approval on load | **Fixed**: propose → explicit human Approve click → execute consumes receipt (session flow); nothing auto-approves |
| 4. Mock-only defaults | Preserved semantics: real tools remain restricted + receipt-gated; autonomous stays False |
| 5. String-prefix path containment | Already canonical (`Path.resolve` + `is_relative_to`) — verified, kept |
| 6. Symlink detect-not-block | Already **blocks** by default in `WorkspaceSandbox` — verified, kept |
| 7. `.` subpath wildcard | Retained deliberately (whole-workspace at restricted level) + containment checks still apply |
| 8. Terminal string blacklist | Existing allowlist + trusted-root executable resolution + approval receipts for python/git/pytest — kept; new code execution uses isolated subprocess instead of host `exec` |
| 9. Untrusted executable PATH | Trusted-roots resolution already present — kept |
| 10. Self-approval | ApprovalSystem requires external principal + action-bound verification — kept and now exercised correctly in Studio |
| 11. Model could modify security config | SafeguardProtection still blocks writes to protected paths (tested) |

New surface review:
- **Checkpoint loading**: `weights_only=True` only; arch-version dispatch; safetensors preferred. Test asserts no `weights_only=False` remains in the loader.
- **API**: binds `127.0.0.1` by default (env-overridable for previews), Bearer key when configured, rate limits, size caps, validated generation params. `POST /api/code/run` runs code only in a scrubbed-env subprocess with timeouts, and requires the API key when one is configured.
- **Memory**: rejects apparent secrets at write time; scoped isolation tested.
- **MCP server**: read/compute-only tools registered; no side-effecting tool exists to approve.
- **Orchestrator**: approval-request subtasks are returned, never executed; deadline + retry budgets enforced.

No security file was weakened to make any test pass; the one pre-existing failing area
(Windows-path tokenizer records) was fixed in the loader, not by loosening checks.
