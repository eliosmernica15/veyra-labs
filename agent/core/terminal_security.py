#!/usr/bin/env python3
"""Agent framework: controlled terminal command execution with allowlist policy."""
from __future__ import annotations

import subprocess
import shlex
import time
import os
import pathlib
import re
import shutil
import sys
from typing import List, Optional, Dict, Any, Tuple, Callable
from agent.core.agent_state import AgentContext
from agent.core.permission import PermissionEnforcer
from agent.core.approval_system import ApprovalSystem
from agent.core.prompt_injection import PromptInjectionFilter


# Allowlisted commands for development/test inspection
# These are read-only or safe development commands
ALLOWED_COMMANDS = {
    "python": {"max_args": 10, "allowed_flags": ["-m", "--version", "-V", "--help"], "allowed_subcommands": ["pytest", "python", "py"], "dangerous_patterns": ["rm ", "del ", "format", "mkfs", "dd if=", "eval(", "exec(", "__import__", "os.system", "subprocess.call", "subprocess.run"]},
    "pytest": {"max_args": 15, "allowed_flags": ["-v", "-x", "--tb=short", "-q", "-k"], "dangerous_patterns": []},
    "cat": {"max_args": 5, "allowed_flags": [], "dangerous_patterns": ["/etc/", "/usr/", "/bin/", "/sbin/", "/lib/", "/sys/", "/proc/", ".env"]},
    "ls": {"max_args": 10, "allowed_flags": ["-l", "-a", "-h"], "dangerous_patterns": ["/etc/", "/usr/", "/bin/", "/sbin/", "/lib/", "/sys/"]},
    "pwd": {"max_args": 1, "allowed_flags": [], "dangerous_patterns": []},
    "echo": {"max_args": 10, "allowed_flags": [], "dangerous_patterns": []},
    "grep": {"max_args": 10, "allowed_flags": ["-r", "-n", "-l", "-i", "-v", "-c", "-o"], "dangerous_patterns": ["/etc/shadow", "/etc/passwd"]},
    "head": {"max_args": 3, "allowed_flags": ["-n", "-c"], "dangerous_patterns": []},
    "git": {"max_args": 8, "allowed_flags": ["status", "log", "--oneline", "-n1", "branch", "rev-parse", "--short", "--abbrev-commit"], "dangerous_patterns": ["push", "pull", "remote", "add -A .", "reset --hard", "clean -f", "checkout -- .", "rebase"]},
}

# Python interpreter binaries on POSIX resolve to versioned names (python3.12, ...).
_PYTHON_BINARY_RE = re.compile(r"^python(\d+(\.\d+)*)?$", re.IGNORECASE)
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")

# Secret filenames that must never be exposed through terminal arguments,
# regardless of which allowlisted command is used.
_SECRET_BASENAMES = frozenset({
    ".env", "credentials", "credentials.json", "credentials.yaml", "credentials.yml",
    "secrets", "secrets.json", "secrets.yaml", "secrets.yml", "id_rsa", "id_ed25519",
    ".netrc", ".npmrc", ".pypirc",
})
_SECRET_NAME_SUFFIXES = (".env", ".pem", ".p12", ".pfx", ".key")
_SECRET_NAME_PREFIXES = (".env.", "id_rsa.", "id_ed25519.")


class TerminalSecurityError(Exception):
    pass


class TerminalCommandEnforcer:
    """Controlled command-execution subsystem with restrictive policy.

    Requirements enforced:
    - command validation against allowlist
    - executable validation (full path or known binary)
    - argument validation (flags checked, argument count limited)
    - workspace restriction (commands executed with workspace as cwd)
    - timeout enforcement
    - maximum output size
    - process termination on timeout
    - exit code capture
    - stdout/stderr separation
    - audit logging interface (must be called externally)
    - dangerous commands blocked by policy (not just blacklisting)
    """

    def __init__(
        self,
        allowed_commands: Optional[Dict[str, Any]] = None,
        workspace: str = ".",
        max_output_bytes: int = 1024 * 1024,
        timeout_seconds: float = 30.0,
        permission_level: str = "restricted",
        permission_enforcer: Optional[PermissionEnforcer] = None,
        permission_context: Optional[AgentContext] = None,
        approval_system: Optional[ApprovalSystem] = None,
        approval_verifier: Optional[Callable[[Dict[str, Any], Dict[str, Any]], bool]] = None,
    ):
        self.allowed_commands = allowed_commands or ALLOWED_COMMANDS
        self.workspace = workspace
        self.max_output_bytes = max_output_bytes
        self.timeout_seconds = timeout_seconds
        self.audit_events: List[Dict[str, Any]] = []
        self.permission_level = permission_enforcer.level if permission_enforcer else permission_level
        self.permission_enforcer = permission_enforcer or PermissionEnforcer(permission_level)
        self.permission_context = permission_context or AgentContext(permission_level=permission_level)
        self.approvals = approval_system or ApprovalSystem(receipt_verifier=approval_verifier)
        self.output_filter = PromptInjectionFilter()
        self.trusted_executable_roots = []
        if os.name == "nt":
            system_root = pathlib.Path(os.environ.get("SystemRoot", r"C:\Windows"))
            program_files = os.environ.get("ProgramFiles")
            program_files_x86 = os.environ.get("ProgramFiles(x86)")
            if program_files:
                self.trusted_executable_roots.append(pathlib.Path(program_files))
            if program_files_x86:
                self.trusted_executable_roots.append(pathlib.Path(program_files_x86))
            self.trusted_executable_roots.extend([
                system_root / "System32",
                system_root / "SysWOW64",
            ])
        else:
            self.trusted_executable_roots.extend(
                pathlib.Path(path) for path in ("/usr/bin", "/bin", "/usr/local/bin")
            )

    @staticmethod
    def _canonical_command_name(binary_name: str) -> str:
        """Normalize platform/version-specific interpreter names to allowlist keys."""
        name = binary_name.lower()
        if name.endswith(".exe"):
            name = name[:-4]
        if _PYTHON_BINARY_RE.match(name):
            return "python"
        return name

    @staticmethod
    def _forbidden_path_reason(arg: str, workspace_root: pathlib.Path) -> Optional[str]:
        """Reject secret files and paths that resolve outside the workspace."""
        if not arg or arg.startswith("-") or any(ch.isspace() for ch in arg):
            return None
        normalized = arg.replace("\\", "/")
        base = normalized.rsplit("/", 1)[-1].lower()
        if (
            base in _SECRET_BASENAMES
            or base.endswith(_SECRET_NAME_SUFFIXES)
            or base.startswith(_SECRET_NAME_PREFIXES)
        ):
            return f"Secret file '{arg}' is not accessible from terminal commands."
        is_absolute = (
            normalized.startswith("/")
            or normalized.startswith("~")
            or bool(_WINDOWS_DRIVE_RE.match(arg))
            or arg.startswith("\\\\")
        )
        has_escape = ".." in pathlib.PurePosixPath(normalized).parts
        if not is_absolute and not has_escape:
            return None
        if os.name != "nt" and (_WINDOWS_DRIVE_RE.match(arg) or arg.startswith("\\\\")):
            return f"Path '{arg}' resolves outside the allowed workspace."
        try:
            raw_path = os.path.expanduser(arg) if normalized.startswith("~") else arg
            candidate = (
                pathlib.Path(raw_path).resolve()
                if is_absolute
                else (workspace_root / raw_path).resolve()
            )
            if not candidate.is_relative_to(workspace_root):
                return f"Path '{arg}' resolves outside the allowed workspace."
        except (OSError, ValueError):
            return f"Path '{arg}' could not be safely resolved within the workspace."
        return None

    def validate_command(self, command_str: str) -> Dict[str, Any]:
        """Validate a command string against the security policy."""
        result = {
            "valid": False,
            "command_str": command_str,
            "allowed": False,
            "executable": None,
            "arguments": [],
            "flags": [],
            "danger_detected": False,
            "danger_reason": None,
            "allowed_command_name": None,
        }
        try:
            parts = shlex.split(command_str)
        except Exception as exc:
            result["danger_reason"] = f"Failed to parse command: {exc}"
            result["danger_detected"] = True
            return result
        if not parts:
            result["danger_reason"] = "Empty command"
            result["danger_detected"] = True
            return result
        executable = parts[0]
        args = parts[1:]
        result["executable"] = executable
        result["arguments"] = args
        flags = [a for a in args if a.startswith("-")]
        non_flags = [a for a in args if not a.startswith("-")]
        result["flags"] = flags

        # Check executable exists and is allowed
        executable_path = self._resolve_executable(executable)
        if executable_path is None:
            result["danger_reason"] = f"Executable '{executable}' not found in trusted locations."
            result["danger_detected"] = True
            return result
        else:
            base_name = self._canonical_command_name(pathlib.Path(executable_path).name)
            allowed_cmd = self.allowed_commands.get(base_name)
            if allowed_cmd is None:
                result["danger_reason"] = f"Executable '{executable_path}' not in allowlist."
                result["danger_detected"] = True
                return result
            result["allowed_command_name"] = base_name
            result["allowed"] = True
            result["resolved_executable"] = executable_path

        if result.get("allowed_command_name") is None:
            result["danger_detected"] = True
            result["danger_reason"] = f"Command '{executable}' not allowed by policy."
            return result

        allowed_config = self.allowed_commands.get(result["allowed_command_name"], {})

        # Check flag restrictions
        allowed_flags = allowed_config.get("allowed_flags", [])
        if allowed_flags:
            for flag in flags:
                # Flags must match exactly one of the allowed patterns
                # For simplicity: exact match or starts with allowed
                matched = False
                for allowed_flag in allowed_flags:
                    if flag == allowed_flag:
                        matched = True
                        break
                if not matched:
                    # Check if any allowed flag is a prefix (e.g., -n allows -n 10?)
                    # We'll be strict: exact match for simplicity and security
                    # Some flags have arguments; we can allow if flag starts with allowed and rest is non-negative number
                    strict = True
                    if strict and not matched:
                        result["danger_reason"] = f"Flag '{flag}' not allowed for command '{result['allowed_command_name']}'. Allowed: {allowed_flags}"
                        result["danger_detected"] = True
                        return result

        # Check maximum arguments
        max_args = allowed_config.get("max_args", 0)
        if max_args > 0 and len(args) > max_args:
            result["danger_reason"] = f"Too many arguments ({len(args)} > {max_args}) for command '{result['allowed_command_name']}'."
            result["danger_detected"] = True
            return result

        # Check dangerous patterns in arguments (not flags)
        dangerous_patterns = allowed_config.get("dangerous_patterns", [])
        combined_args_str = " ".join(args)
        for pattern in dangerous_patterns:
            # Check if pattern appears in combined string or any argument
            if pattern in combined_args_str or any(pattern in str(arg) for arg in args):
                result["danger_reason"] = f"Dangerous pattern '{pattern}' detected in arguments."
                result["danger_detected"] = True
                return result

        # Path policy: secret files and paths outside the workspace are blocked
        # even on POSIX where 'cat', 'head' and 'grep' exist in trusted roots.
        workspace_root = pathlib.Path(self.workspace).resolve()
        for arg in args:
            reason = self._forbidden_path_reason(str(arg), workspace_root)
            if reason is not None:
                result["danger_reason"] = reason
                result["danger_detected"] = True
                return result

        # Additional Python-specific validation
        if result["allowed_command_name"] == "python":
            if "-c" in flags or any(flag.startswith("-c") for flag in flags):
                result["danger_reason"] = "Python inline code execution (-c) is not allowed by policy."
                result["danger_detected"] = True
                return result
            safe_python_subs = ["-m", "pytest", "python", "py"]
            safe_modules = ["pytest", "tokenizers", "torch", "fastapi", "pydantic", "sqlite3", "json", "re"]
            if "-m" in flags:
                try:
                    module = args[args.index("-m") + 1]
                except (ValueError, IndexError):
                    result["danger_reason"] = "Python -m requires a module name."
                    result["danger_detected"] = True
                    return result
                if module not in safe_modules and not any(module.startswith(m + ".") for m in safe_modules):
                    result["danger_reason"] = f"Python module '{module}' not in safe module allowlist."
                    result["danger_detected"] = True
                    return result
            if non_flags:
                subcmd = non_flags[0]
                if subcmd not in safe_python_subs:
                    result["danger_reason"] = f"Python subcommand '{subcmd}' not allowed."
                    result["danger_detected"] = True
                    return result

        # Final validation: no dangerous patterns in full command string for commands with specific restrictions
        result["valid"] = True
        result["allowed"] = True
        return result

    def _resolve_executable(self, executable_name: str) -> Optional[str]:
        requested = pathlib.Path(executable_name)
        requested_name = requested.name.lower()
        if requested_name in {"python", "python.exe"} or _PYTHON_BINARY_RE.match(requested_name):
            # On POSIX, sys.executable often resolves to a versioned binary such
            # as python3.12; canonicalize it back to the allowlisted 'python'.
            interpreter = pathlib.Path(sys.executable).resolve()
            return str(interpreter) if interpreter.is_file() else None
        resolved = shutil.which(executable_name)
        if resolved:
            try:
                target = pathlib.Path(resolved).resolve()
                trusted = any(
                    target == root or root.resolve() in target.parents
                    for root in self.trusted_executable_roots
                )
                if target.is_file() and trusted:
                    return str(target)
            except Exception:
                pass
        return None

    def build_approval_binding(self, command_str: str) -> Dict[str, Any]:
        return {
            "operation": "run_shell",
            "command": command_str,
            "workspace": str(pathlib.Path(self.workspace).resolve()),
            "permission_level": self.permission_level,
        }

    def _sanitize_output(self, output: str) -> str:
        if not output:
            return ""
        return self.output_filter.sanitize_for_model_input(
            output,
            max_length=self.max_output_bytes,
        )

    def _build_isolated_env(self) -> Dict[str, str]:
        """Environment for executed commands: inherited but stripped of secrets.

        The agent must not hand API keys, tokens or passwords to a subprocess,
        where they could leak through output or a child process.
        """
        secret_markers = (
            "API_KEY", "APIKEY", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL",
            "PRIVATE_KEY", "ACCESS_KEY", "AUTH_TOKEN",
        )
        secret_suffixes = ("_KEY", "_SECRET", "_TOKEN", "_PASSWORD", "_PASSWD", "_CREDENTIALS")
        env: Dict[str, str] = {}
        for name, value in os.environ.items():
            upper = name.upper()
            if any(marker in upper for marker in secret_markers) or upper.endswith(secret_suffixes):
                continue
            env[name] = value
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def execute(
        self,
        command_str: str,
        capture_output: bool = True,
        approval_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        result = {
            "status": "started",
            "command_str": command_str,
            "stdout": "",
            "stderr": "",
            "exit_code": None,
            "timeout": False,
            "audit_logged": False,
            "duration_seconds": 0.0,
        }
        if not self.permission_enforcer.is_tool_allowed("run_shell", self.permission_context):
            result["status"] = "blocked"
            result["exit_code"] = -1
            result["stderr"] = "COMMAND BLOCKED: Permission policy does not allow terminal execution."
            self.audit_events.append({
                "timestamp": time.time(),
                "command_str": command_str,
                "status": "blocked",
                "reason": "Terminal execution is not allowed by the permission policy.",
                "exit_code": -1,
            })
            return result
        # Validate before execution
        validation = self.validate_command(command_str)
        result["validation"] = validation
        if validation.get("danger_detected"):
            result["status"] = "blocked"
            result["exit_code"] = -1
            result["stderr"] = f"COMMAND BLOCKED BY SECURITY POLICY: {validation.get('danger_reason')}"
            self.audit_events.append({
                "timestamp": time.time(),
                "command_str": command_str,
                "status": "blocked",
                "reason": validation.get("danger_reason"),
                "exit_code": -1,
            })
            return result
        if not validation.get("valid"):
            result["status"] = "blocked"
            result["exit_code"] = -1
            result["stderr"] = f"COMMAND BLOCKED BY SECURITY POLICY: {validation.get('danger_reason') or 'Not valid'}"
            self.audit_events.append({
                "timestamp": time.time(),
                "command_str": command_str,
                "status": "blocked",
                "reason": validation.get("danger_reason"),
                "exit_code": -1,
            })
            return result

        # Parse command into list for subprocess (shell=False requires list)
        try:
            command_parts = shlex.split(command_str)
        except Exception as exc:
            result["status"] = "blocked"
            result["exit_code"] = -1
            result["stderr"] = f"COMMAND BLOCKED BY SECURITY POLICY: Failed to parse command: {exc}"
            self.audit_events.append({
                "timestamp": time.time(),
                "command_str": command_str,
                "status": "blocked",
                "reason": f"Failed to parse command: {exc}",
                "exit_code": -1,
            })
            return result

        executable_path = validation.get("resolved_executable")
        if not executable_path:
            result["status"] = "blocked"
            result["exit_code"] = -1
            result["stderr"] = "COMMAND BLOCKED BY SECURITY POLICY: Trusted executable resolution failed."
            self.audit_events.append({
                "timestamp": time.time(),
                "command_str": command_str,
                "status": "blocked",
                "reason": "Trusted executable resolution failed.",
                "exit_code": -1,
            })
            return result

        if not approval_id or not self.approvals.consume_approval(
            approval_id,
            self.build_approval_binding(command_str),
        ):
            result["status"] = "blocked"
            result["exit_code"] = -1
            result["stderr"] = "COMMAND BLOCKED: A valid, unconsumed external approval is required."
            self.audit_events.append({
                "timestamp": time.time(),
                "command_str": command_str,
                "status": "blocked",
                "reason": "Missing, invalid, mismatched, or consumed approval.",
                "exit_code": -1,
            })
            return result

        # Replace executable name with absolute path in command parts
        command_parts[0] = executable_path

        # Execute with workspace restriction
        start_time = time.time()
        try:
            process = subprocess.Popen(
                command_parts,
                shell=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self.workspace,
                env=self._build_isolated_env(),
                text=True,
            )
            try:
                stdout, stderr = process.communicate(timeout=self.timeout_seconds)
                duration = time.time() - start_time
                result["status"] = "completed"
                result["stdout"] = self._sanitize_output(stdout[:self.max_output_bytes])
                result["stderr"] = self._sanitize_output(stderr[:self.max_output_bytes])
                result["exit_code"] = process.returncode
                result["timeout"] = False
                result["duration_seconds"] = duration
            except subprocess.TimeoutExpired:
                # Hard termination on timeout
                process.kill()
                process.wait()
                stdout_remain, stderr_remain = "", ""
                try:
                    stdout_remain, stderr_remain = process.communicate(timeout=5)
                except Exception:
                    pass
                duration = time.time() - start_time
                result["status"] = "timeout"
                result["stdout"] = self._sanitize_output(stdout_remain[:self.max_output_bytes])
                result["stderr"] = self._sanitize_output(stderr_remain[:self.max_output_bytes])
                result["exit_code"] = None
                result["timeout"] = True
                result["duration_seconds"] = duration
                result["stderr"] = (result.get("stderr", "") or "") + f"\n[SECURITY: Command exceeded timeout ({self.timeout_seconds}s) and was terminated.]"
        except Exception as exc:
            duration = time.time() - start_time
            result["status"] = "error"
            result["stderr"] = f"Execution error: {exc}"
            result["exit_code"] = -1
            result["duration_seconds"] = duration

        # Audit event
        audit_event = {
            "timestamp": time.time(),
            "command_str": command_str,
            "status": result["status"],
            "exit_code": result.get("exit_code"),
            "timeout": result.get("timeout", False),
            "duration_seconds": result.get("duration_seconds", 0.0),
            "workspace": self.workspace,
            "max_output_bytes": self.max_output_bytes,
        }
        self.audit_events.append(audit_event)
        result["audit_logged"] = True
        return result
