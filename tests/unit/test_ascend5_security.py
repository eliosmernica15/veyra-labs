#!/usr/bin/env python3
"""ASCEND-5 §12/§16 invariants — these tests fail loudly if anyone weakens them."""
import inspect
from pathlib import Path

from agent.core.config import AGENT_AUTONOMOUS_EXECUTION


def test_autonomous_execution_invariant_false():
    assert AGENT_AUTONOMOUS_EXECUTION is False


def test_loop_enforces_invariant_and_permissions_alias():
    from agent.core.loop import AgentLoop
    src = inspect.getsource(AgentLoop.execute_action)
    assert "AGENT_AUTONOMOUS_EXECUTION" in src.split("\n")[0:8].__str__() or \
        "execute_blocked_autonomous_invariant" in src
    init_src = inspect.getsource(AgentLoop.__init__)
    assert "self.permissions = self.enforcer" in init_src


def test_checkpoint_loading_is_weights_only():
    src = Path("ml/training/checkpoint.py").read_text()
    assert "weights_only=True" in src
    assert 'weights_only=False' not in src


def test_api_binds_localhost_by_default():
    src = Path("services/api/main.py").read_text()
    assert 'os.getenv("VEYRA_API_HOST", "127.0.0.1")' in src
    assert 'uvicorn.run(app, host=API_HOST' in src


def test_studio_does_not_programmatically_authorize_on_load():
    src = Path("apps/studio/app.py").read_text()
    # approval must be inside a button handler, not at module/tab execution time
    approve_lines = [ln for ln in src.splitlines() if "approve_action" in ln]
    assert approve_lines and all("studio-user" not in ln or "approver" in ln or "granted" in ln for ln in approve_lines)


def test_code_execution_never_uses_host_exec():
    src = Path("ml/tools/code_engine.py").read_text()
    assert "exec(" not in src.replace("execution", "")
    assert "subprocess.run" in src and "scrubbed" in src.lower()


def test_safeguard_protects_security_config():
    from agent.core.safeguard_protection import SafeguardProtection
    guard = SafeguardProtection()
    result = guard.check_write_permission("agent/core/config.py")
    assert result.get("protected") is True or result.get("allowed") is False
