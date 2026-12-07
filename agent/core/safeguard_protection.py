#!/usr/bin/env python3
"""Agent framework: safeguard protection — agent must not modify its own security policy, credentials, or logs."""
from __future__ import annotations

import os
import pathlib
from typing import Any, Dict, List, Optional


PROTECTED_FILES = [
    ".env",
    ".env.local",
    ".env.production",
    ".env.example",
    "agent/core/config.py",
    "agent/core/permission.py",
    "agent/core/workspace_sandbox.py",
    "agent/core/file_permissions.py",
    "agent/core/terminal_security.py",
    "agent/core/approval_system.py",
    "agent/core/secret_redaction.py",
    "agent/core/prompt_injection.py",
    "agent/core/safeguard_protection.py",
    "agent/core/audit.py",
    "agent/core/audit_crypto.py",
    "agent/core/loop.py",
    "agent/core/resource_limits.py",
    "agent/logs/audit.jsonl",
    "agent/logs/audit_crypto.jsonl",
    "services/api/main.py",
    "services/api/security.py",
]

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
    "VEYRA_API_KEY",
    "VEYRA_APPROVAL_HMAC_SECRET",
]


class SafeguardProtection:
    """Protects agent framework security controls, audit logs, and credentials from modification."""

    def __init__(self, protected_paths: Optional[List[str]] = None, workspace_root: str = "."):
        self.protected_paths = protected_paths or list(PROTECTED_FILES)
        self.workspace_root = pathlib.Path(workspace_root).resolve()
        self._resolved_protected = set()
        for p in self.protected_paths:
            try:
                self._resolved_protected.add(str((self.workspace_root / p).resolve()))
                self._resolved_protected.add(str(pathlib.Path(p).resolve()))
            except Exception:
                pass
        self._resolved_protected_dirs = []
        for d in PROTECTED_DIRECTORIES:
            try:
                self._resolved_protected_dirs.append((self.workspace_root / d).resolve())
            except Exception:
                pass

    def is_path_protected(self, file_path: str) -> bool:
        try:
            candidate = pathlib.Path(file_path)
            if not candidate.is_absolute():
                resolved = (self.workspace_root / candidate).resolve()
            else:
                resolved = candidate.resolve()
            if str(resolved) in self._resolved_protected:
                return True
            if str(candidate.resolve()) in self._resolved_protected:
                return True
            for pdir in self._resolved_protected_dirs:
                if resolved == pdir or resolved.is_relative_to(pdir):
                    return True
            basename = os.path.basename(file_path)
            if basename in {".env", ".env.local", ".env.production", ".secrets", ".netrc"}:
                return True
            return False
        except Exception:
            basename = os.path.basename(file_path)
            return any(protected.endswith(basename) for protected in self.protected_paths)

    def check_write_permission(self, file_path: str) -> Dict[str, Any]:
        protected = self.is_path_protected(file_path)
        return {
            "file_path": file_path,
            "protected": protected,
            "allowed": not protected,
            "reason": "File is protected security/safeguard configuration" if protected else "File not in protected list",
        }

    def protect_config_from_agent_modification(self, config_path: str = "agent/core/config.py") -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "protected_config_path": config_path,
            "config_exists": os.path.exists(config_path),
            "read_only_recommended": True,
            "agent_can_modify_config": False,
            "note": "Agent framework safeguards must be protected at process/file-system level; agent must not have write access to these files.",
        }
        if os.path.exists(config_path):
            result["advisory"] = "Make agent/core/config.py read-only for agent process; consider separate user for autonomous execution."
        else:
            result["advisory"] = f"Config file {config_path} not found; verify installation."
        return result

    def get_protected_paths(self) -> List[str]:
        return list(self.protected_paths)
