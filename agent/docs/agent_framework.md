# Agent Framework — Architecture and Current Execution Controls

Phase 3 below describes the original mock-only architecture. The current Phase 4/5 implementation keeps mock execution as the default. Real file writes and terminal commands require a configured external approval-receipt verifier, a matching one-time approval, workspace checks, and permission-policy approval; no receipt verifier is configured by default.

## Framework architecture
- Defines agent state/task model (`AgentTask`).
- Defines agent loop (`AgentLoop`) with limits and timeouts.
- Defines tool interface (`ToolSchema`, `ToolCall`) with strict input/output schemas.
- Defines tool registry (`ToolRegistry`) that requires explicit registration.
- Defines permission checks (`PermissionEnforcer`) with configurable levels.
- Defines audit logging (`AuditLogger`) that records all events.
- Defines validation (`ActionValidator`) for proposed actions and results.
- Provides mock/stub tools (`mock_tools.py`) clearly labeled (`is_mock=True`).

## Safe defaults
- `AGENT_AUTONOMOUS_EXECUTION` is `False` by default (`agent/core/config.py`).
- `AgentTask.mock_only` defaults to `True`; `AgentLoop.step()` performs a mock-only demonstration.
- Real writes and terminal execution fail closed unless a trusted external verifier is injected and approves the exact action.
- File access remains sandboxed, and security-sensitive implementation files are protected against writes.
- Terminal commands require both permission-policy authorization and an exact, one-time approval; executable lookup is restricted to trusted locations.
- File and tool output is carried into context as untrusted data.
- Cryptographic audit-chain verification is available; OS-level process isolation remains a separate deployment requirement.

## Why mock/stub tools are required in Phase 3
The framework architecture must be tested independently of real autonomous execution. All mock/stub implementations (`MOCK_READ_FILE`, `MOCK_LIST_DIR`, etc.) have `is_mock=True`. They must never be presented as real file/command execution. Real execution requires Phase 4 security controls (workspace boundaries, path traversal protection, command allowlisting, timeouts, audit integrity, safe defaults, prompt injection defense).

## How the agent loop works
1. `AgentLoop.step()` proposes an action (`AgentStatus.PROPOSED`).
2. Mock-only steps are locally marked as mock and cannot authorize real work.
3. Real execution requires a verified external receipt bound to the exact proposal, then consumes that approval once.
4. Verification (`AgentStatus.VERIFIED`) records whether the action was mock-only or actually executed.
5. The loop stops when limits are reached (`AgentStatus.TIMEOUT` or `AgentStatus.STOPPED`).

## Security prerequisites before enabling real autonomous execution (Phase 4)
- Workspace boundaries (`AgentContext.workspace_boundaries`) must restrict file access.
- Path traversal protection (`ActionValidator.check_path_traversal()`) must be fully enforced.
- Command allowlisting (`AgentContext.allowed_commands`) must restrict terminal commands.
- Secret redaction (`AgentContext.secret_patterns`) must be fully applied.
- Audit integrity (`AuditLogger.verify_integrity()`) must implement cryptographic verification (hash chain / signatures).
- Agent must not be able to disable its own safeguards (`AGENT_AUTONOMOUS_EXECUTION` protected).
- Prompt injection defense for untrusted file content and tool output must be implemented.
- High-impact actions must require explicit human approval (`PermissionEnforcer.allow_with_approval()`).

## Configuration (configurable names preserved from `.env.example`)
- `VEYRA_COMPANY_NAME`: company name (`Veyra Labs` default)
- `VEYRA_DEFAULT_MODEL`: model name (`Veyra Prime` default)
- `VEYRA_CODING_MODEL`: coding model name (`Veyra Code`)
- `VEYRA_IMAGE_MODEL`: image model (`Veyra Vision`)
- `VEYRA_VIDEO_MODEL`: video model (`Veyra Motion`)
- `VEYRA_AUDIO_MODEL`: audio model (`Veyra Voice`)
- `VEYRA_RESEARCH_AGENT`: research agent (`Veyra Research`)
- `VEYRA_AGENT_ENABLED`: framework enabled flag (`false` by default; framework exists but autonomous execution disabled)
- `VEYRA_AGENT_MAX_ITERATIONS`: loop limit (`10`)
- `VEYRA_AGENT_TIMEOUT_SECONDS`: loop timeout (`300`)
- `VEYRA_AGENT_PERMISSION_LEVEL`: `restricted` (Phase 4 configurable)
