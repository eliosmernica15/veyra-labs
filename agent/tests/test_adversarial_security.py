#!/usr/bin/env python3
"""Adversarial security regression tests verifying Phase 1 security hardening."""
from __future__ import annotations

import os
from pathlib import Path
import pytest

from agent.core.approval_system import ApprovalSystem, ApprovalTokenAuthority
from agent.core.audit_crypto import CryptographicAuditLogger
from agent.core.config import AGENT_AUTONOMOUS_EXECUTION
from agent.core.loop import AgentLoop
from agent.core.agent_state import AgentContext, AgentTask
from agent.core.safeguard_protection import SafeguardProtection
from agent.core.terminal_security import TerminalCommandEnforcer
from agent.core.workspace_sandbox import WorkspaceSandbox


class TestAdversarialSymlinkAndSandbox:
    def _symlink(self, target: str, link: str) -> None:
        try:
            os.symlink(target, link)
        except OSError as exc:
            # Windows without Developer Mode / SeCreateSymbolicLink privilege
            # cannot create symlinks at all; skip rather than error.
            if exc.winerror == 1314:  # ERROR_PRIVILEGE_NOT_HELD
                pytest.skip(f"symlink creation not permitted on this host: {exc}")
            raise

    def test_symlink_escape_blocked_before_resolve(self, tmp_path: Path):
        workspace = tmp_path / "ws"
        workspace.mkdir()
        outside = tmp_path / "outside_secret.txt"
        outside.write_text("TOP_SECRET=12345", encoding="utf-8")

        tests_dir = workspace / "tests"
        tests_dir.mkdir()
        symlink_file = tests_dir / "escape_link.txt"
        self._symlink(str(outside), str(symlink_file))

        sandbox = WorkspaceSandbox(workspace_roots=[str(workspace)], allowed_subpaths=["tests/"], allow_symlinks=False)
        res = sandbox.resolve_path("tests/escape_link.txt", str(workspace))
        assert res["symlink_detected"] is True
        assert res["allowed"] is False
        assert "symlink" in (res["error"] or "").lower()

    def test_symlink_inside_workspace_also_blocked_by_default(self, tmp_path: Path):
        workspace = tmp_path / "ws"
        workspace.mkdir()
        real_file = workspace / "real.txt"
        real_file.write_text("hello", encoding="utf-8")
        link_file = workspace / "link.txt"
        self._symlink(str(real_file), str(link_file))

        sandbox = WorkspaceSandbox(workspace_roots=[str(workspace)], allowed_subpaths=["."], allow_symlinks=False)
        res = sandbox.resolve_path("link.txt", str(workspace))
        assert res["symlink_detected"] is True
        assert res["allowed"] is False
        with pytest.raises(PermissionError):
            sandbox.open_safe_read("link.txt", str(workspace))

    def test_nul_byte_and_dotdot_traversal_blocked(self, tmp_path: Path):
        sandbox = WorkspaceSandbox(workspace_roots=[str(tmp_path)], allowed_subpaths=["tests/"])
        assert sandbox.resolve_path("tests/\x00evil.py", str(tmp_path))["allowed"] is False
        assert sandbox.resolve_path("tests/../../etc/hosts", str(tmp_path))["allowed"] is False


class TestAdversarialHMACApproval:
    def test_self_approval_principals_rejected(self):
        approval = ApprovalSystem(require_signed_token=False)
        approval.request_approval("act_1", "Modify file", "standard")
        for bad_principal in ("agent", "self", "model", "veyra", "assistant", "subagent"):
            res = approval.approve_action("act_1", approved_by=bad_principal)
            assert res["approved"] is False
            assert approval.is_approved("act_1") is False

    def test_strict_hmac_token_required_and_bound_to_exact_action(self):
        authority = ApprovalTokenAuthority(secret_key=b"test-authority-secret-key-32byte")
        approval = ApprovalSystem(require_signed_token=True, token_authority=authority)
        binding_a = {"tool": "edit_file", "path": "tests/a.py"}
        binding_b = {"tool": "edit_file", "path": "agent/core/config.py"}
        approval.request_approval("act_strict", "Edit tests/a.py", "standard", action_binding=binding_a)

        # Free-form username without HMAC token MUST fail when require_signed_token=True
        unsigned = approval.approve_action("act_strict", approved_by="alice")
        assert unsigned["approved"] is False
        assert approval.is_approved("act_strict") is False

        # Forged signature MUST fail
        forged_token = {
            "action_id": "act_strict",
            "principal": "alice",
            "binding_hash": approval.compute_binding_hash(binding_a),
            "issued_at": 1.0,
            "expires_at": 9999999999.0,
            "nonce": "deadbeef",
            "signature": "00" * 32,
        }
        assert approval.approve_action("act_strict", approved_by="alice", auth_token=forged_token)["approved"] is False

        # Valid signed token succeeds for binding_a, fails consumption for binding_b, and cannot be replayed
        valid_token = approval.issue_human_approval_token("act_strict", principal="alice")
        granted = approval.approve_action("act_strict", approved_by="alice", auth_token=valid_token)
        assert granted["approved"] is True
        assert granted["cryptographically_verified"] is True
        assert approval.consume_approval("act_strict", action_binding=binding_b) is False
        assert approval.consume_approval("act_strict", action_binding=binding_a) is True
        # Single-use: second consume fails
        assert approval.consume_approval("act_strict", action_binding=binding_a) is False

        # Replay of same token nonce on a new request fails. Action ids are
        # single-use (re-requesting "act_strict" raises, see
        # test_agent_loop_checks_read_binding_before_real_access's companion
        # approval-binding test), so the replay probe uses a fresh request id
        # with the same nonce - the nonce replay check itself is unchanged.
        approval.request_approval("act_strict_replay", "Edit tests/a.py", "standard", action_binding=binding_a)
        replay_token = dict(valid_token)
        replay_token["action_id"] = "act_strict_replay"
        # Re-sign for the new action id with the same nonce so only the
        # nonce-replay guard can reject it.
        import hashlib as _hashlib
        import hmac as _hmac

        payload = "|".join([
            replay_token["action_id"],
            replay_token["principal"],
            replay_token["binding_hash"],
            f"{replay_token['issued_at']:.6f}",
            f"{replay_token['expires_at']:.6f}",
            replay_token["nonce"],
        ])
        replay_token["signature"] = _hmac.new(
            authority._secret, payload.encode("utf-8"), _hashlib.sha256
        ).hexdigest()
        replay = approval.approve_action(
            "act_strict_replay", approved_by="alice", auth_token=replay_token
        )
        assert replay["approved"] is False


class TestAdversarialAuditAndSafeguards:
    def test_audit_redacts_secrets_and_detects_payload_tampering(self, tmp_path: Path):
        log_path = tmp_path / "audit.jsonl"
        audit = CryptographicAuditLogger(log_path=log_path)
        audit.log("tool_call", {"api_key": "sk-supersecret99999", "note": "password=my_secret_pw"})

        raw = log_path.read_text(encoding="utf-8")
        assert "sk-supersecret99999" not in raw
        assert "my_secret_pw" not in raw
        assert audit.verify_integrity()["chain_valid"] is True

        # Tamper with event text without changing entry_hash -> must be caught!
        tampered = raw.replace("tool_call", "benign_op")
        log_path.write_text(tampered, encoding="utf-8")
        check = audit.verify_integrity()
        assert check["chain_valid"] is False
        assert check["broken_at"] == 0

    def test_safeguards_block_audit_api_and_checkpoint_writes(self):
        sg = SafeguardProtection()
        for protected in (
            "agent/core/config.py",
            "agent/core/audit_crypto.py",
            "agent/core/loop.py",
            "agent/logs/audit_crypto.jsonl",
            "services/api/main.py",
            "checkpoints/checkpoint_final.pt",
            ".git/config",
            ".env",
        ):
            res = sg.check_write_permission(protected)
            assert res["protected"] is True, f"Expected {protected} to be protected"
            assert res["allowed"] is False


class TestAdversarialTerminalAndPromptInjection:
    def test_terminal_blocks_python_dash_c_and_outside_paths(self, tmp_path: Path):
        enforcer = TerminalCommandEnforcer(workspace=str(tmp_path))
        assert enforcer.validate_command("python -c 'print(1)'")["danger_detected"] is True
        assert enforcer.validate_command(["python", "-c", "import os"])["danger_detected"] is True
        assert enforcer.validate_command("cat /etc/passwd")["danger_detected"] is True
        assert enforcer.validate_command("cat .env")["danger_detected"] is True
        assert enforcer.validate_command("git push origin master")["danger_detected"] is True

    def test_terminal_env_scrubs_secrets(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("VEYRA_API_KEY", "top-secret-api-key")
        enforcer = TerminalCommandEnforcer(workspace=str(tmp_path))
        env = enforcer._build_isolated_env()
        assert "VEYRA_API_KEY" not in env

    def test_autonomous_execution_remains_false_and_enforced(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        assert AGENT_AUTONOMOUS_EXECUTION is False
        monkeypatch.setattr("agent.core.loop.AGENT_AUTONOMOUS_EXECUTION", True)
        task = AgentTask(objective="Test", max_iterations=2, timeout_seconds=30.0)
        ctx = AgentContext(permission_level="restricted")
        loop = AgentLoop(task=task, context=ctx, workspace_path=str(tmp_path))
        loop.propose_action("Inspect")
        with pytest.raises(RuntimeError, match="AGENT_AUTONOMOUS_EXECUTION"):
            loop.authorize_action(approval=True, approved_by="human")
