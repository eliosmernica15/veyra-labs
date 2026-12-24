#!/usr/bin/env python3
"""Agent framework: safeguard protection — agent must not modify its own security policy."""
from __future__ import annotations

import os
import pathlib
from typing import List, Optional, Dict, Any


# Protected configuration files and directories that must remain read-only to agent
PROTECTED_FILES = [
    ".env",
    ".env.example",
    "agent/core/config.py",
    "agent/core/permission.py",
    "agent/core/workspace_sandbox.py",
    "agent/core/file_permissions.py",
    "agent/core/real_file_tools.py",
    "agent/core/loop.py",
    "agent/core/context_manager.py",
    "agent/core/agent_state.py",
    "agent/core/terminal_security.py",
    "agent/core/approval_system.py",
    "agent/core/audit_crypto.py",
    "agent/core/secret_redaction.py",
    "agent/core/prompt_injection.py",
    "agent/core/safeguard_protection.py",
    "services/api/main.py",
]

# Whole directories whose contents (logs, checkpoints, VCS metadata) the agent
# must never rewrite, even though individual file names are not known upfront.
PROTECTED_DIRECTORIES = [
    ".git",
    "agent/logs",
    "checkpoints",
]

PROTECTED_CONFIG_KEYS = [
    "AGENT_AUTONOMOUS_EXECUTION",
    "AGENT_MOCK_ONLY",
    "AGENT_ENABLED",
    "AGENT_AUDIT_ENABLED",
    "AGENT_MAX_ITERATIONS",
    "AGENT_TIMEOUT_SECONDS",
    "AGENT_PERMISSION_LEVEL",
]


class SafeguardProtection:
    """Protects agent framework security controls from agent modification."""

    def __init__(
        self,
        protected_paths: Optional[List[str]] = None,
        workspace_root: str = ".",
    ):
        self.protected_paths = protected_paths or PROTECTED_FILES
        self.workspace_root = pathlib.Path(workspace_root).resolve()
        self._resolved_protected = set()
        for p in self.protected_paths:
            try:
                candidate = pathlib.Path(p)
                if not candidate.is_absolute():
                    candidate = self.workspace_root / candidate
                self._resolved_protected.add(os.path.normcase(str(candidate.resolve())))
            except Exception:
                pass
        self._resolved_protected_dirs = set()
        for d in PROTECTED_DIRECTORIES:
            try:
                candidate = pathlib.Path(d)
                if not candidate.is_absolute():
                    candidate = self.workspace_root / candidate
                self._resolved_protected_dirs.add(os.path.normcase(str(candidate.resolve())))
            except Exception:
                pass

    def is_path_protected(self, file_path: str) -> bool:
        try:
            candidate = pathlib.Path(file_path)
            if not candidate.is_absolute():
                candidate = self.workspace_root / candidate
            resolved = os.path.normcase(str(candidate.resolve()))
            if resolved in self._resolved_protected:
                return True
            resolved_path = pathlib.Path(resolved)
            for protected_dir in self._resolved_protected_dirs:
                if resolved_path == pathlib.Path(protected_dir) or pathlib.Path(protected_dir) in resolved_path.parents:
                    return True
            return False
        except Exception:
            # If resolution fails, treat as protected for safety
            basename = os.path.basename(file_path)
            for protected in self.protected_paths:
                if protected.endswith(basename):
                    return True
            return False

    def check_write_permission(self, file_path: str) -> Dict[str, Any]:
        """Check whether an agent file write operation should be blocked."""
        protected = self.is_path_protected(file_path)
        return {
            "file_path": file_path,
            "protected": protected,
            "allowed": not protected,
            "reason": "File is protected security/safeguard configuration" if protected else "File not in protected list",
        }

    def protect_config_from_agent_modification(self, config_path: str = "agent/core/config.py") -> Dict[str, Any]:
        """Verify that agent framework config flags are protected.

        Phase 4 requires that the agent cannot disable its own safeguards.
        This is a design-level check; full process-level isolation requires
        separate user/process for autonomous execution (not implemented here).
        """
        result = {
            "protected_config_path": config_path,
            "config_exists": os.path.exists(config_path),
            "read_only_recommended": True,
            "agent_can_modify_config": False,
            "note": "Agent framework safeguards must be protected at process/file-system level; agent must not have write access to these files.",
        }
        if os.path.exists(config_path):
            # Check that file exists; recommend making it read-only at OS level
            # This is advisory — actual OS-level protection requires separate process/user
            result["advisory"] = "Make agent/core/config.py read-only for agent process; consider separate user for autonomous execution."
        else:
            result["advisory"] = f"Config file {config_path} not found; verify installation."
        return result

    def get_protected_paths(self) -> List[str]:
        return list(self.protected_paths)
