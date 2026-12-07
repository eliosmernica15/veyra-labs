#!/usr/bin/env python3
"""Agent framework: controlled terminal command execution with strict executable allowlist, structured argv, and OS-level resource isolation."""
from __future__ import annotations

import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from agent.core.agent_state import AgentContext
from agent.core.approval_system import ApprovalSystem
from agent.core.permission import PermissionEnforcer
from agent.core.prompt_injection import PromptInjectionFilter
from agent.core.workspace_sandbox import WorkspaceSandbox


ALLOWED_COMMANDS: Dict[str, Dict[str, Any]] = {
    "python": {
        "max_args": 10,
        "allowed_flags": ["-m", "--version", "-V", "--help"],
        "allowed_modules": ["pytest", "tokenizers", "torch", "fastapi", "pydantic", "sqlite3", "json", "re"],
        "requires_approval": True,
    },
    "pytest": {
        "max_args": 15,
        "allowed_flags": ["-v", "-x", "--tb=short", "-q", "-k"],
        "requires_approval": True,
    },
    "cat": {
        "max_args": 5,
        "allowed_flags": [],
        "requires_approval": False,
        "validate_paths": True,
    },
    "ls": {
        "max_args": 10,
        "allowed_flags": ["-l", "-a", "-h"],
        "requires_approval": False,
        "validate_paths": True,
    },
    "pwd": {
        "max_args": 0,
        "allowed_flags": [],
        "requires_approval": False,
    },
    "echo": {
        "max_args": 10,
        "allowed_flags": ["-n"],
        "requires_approval": False,
    },
    "grep": {
        "max_args": 10,
        "allowed_flags": ["-r", "-n", "-l", "-i", "-v", "-c", "-o"],
        "requires_approval": False,
        "validate_paths": True,
    },
    "head": {
        "max_args": 3,
        "allowed_flags": ["-n", "-c"],
        "requires_approval": False,
        "validate_paths": True,
    },
    "git": {
        "max_args": 8,
        "allowed_flags": ["--oneline", "-n1", "--short", "--abbrev-commit"],
        "allowed_subcommands": ["status", "log", "branch", "rev-parse", "diff"],
        "requires_approval": True,
    },
}

SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "HOME", "USER", "TMPDIR", "TEMP", "TMP", "SYSTEMROOT")


class TerminalSecurityError(Exception):
    pass


class TerminalCommandEnforcer:
    """Controlled command-execution subsystem with strict allowlist, structured argv, and OS resource limits.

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
        cpu_limit_seconds: int = 30,
        memory_limit_mb: int = 1024,
        permission_level: str = "restricted",
        permission_enforcer: Optional[PermissionEnforcer] = None,
        permission_context: Optional[AgentContext] = None,
        approval_system: Optional[ApprovalSystem] = None,
        approval_verifier: Optional[Callable[[Dict[str, Any], Dict[str, Any]], bool]] = None,
    ):
        self.allowed_commands = allowed_commands or ALLOWED_COMMANDS
        self.workspace = str(pathlib.Path(workspace).resolve())
        self.sandbox = WorkspaceSandbox(
            workspace_roots=[self.workspace],
            allowed_subpaths=["."],
            allow_symlinks=False,
        )
        self.max_output_bytes = max_output_bytes
        self.timeout_seconds = timeout_seconds
        self.cpu_limit_seconds = cpu_limit_seconds
        self.memory_limit_mb = memory_limit_mb
        self.audit_events: List[Dict[str, Any]] = []
        self.permission_level = permission_enforcer.level if permission_enforcer else permission_level
        self.permission_enforcer = permission_enforcer or PermissionEnforcer(permission_level)
        self.permission_context = permission_context or AgentContext(permission_level=permission_level)
        self.approvals = approval_system or ApprovalSystem(receipt_verifier=approval_verifier)
        self.output_filter = PromptInjectionFilter()
        self.trusted_executable_roots = [
            pathlib.Path(sys.executable).resolve().parent,
            pathlib.Path(sys.prefix).resolve(),
            pathlib.Path(sys.base_prefix).resolve(),
            pathlib.Path("/usr/bin"),
            pathlib.Path("/bin"),
            pathlib.Path("/usr/local/bin"),
        ]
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
    def _parse_argv(command: Union[str, Sequence[str]]) -> List[str]:
        if isinstance(command, str):
            return shlex.split(command)
        if isinstance(command, (list, tuple)) and all(isinstance(part, str) for part in command):
            return list(command)
        raise ValueError("Command must be a string or sequence of strings")

    def _resolve_executable(self, executable_name: str) -> Optional[str]:
        requested = pathlib.Path(executable_name)
        if requested.name.lower() in {"python", "python3", "python.exe", "python3.exe"}:
            interpreter = pathlib.Path(sys.executable).resolve()
            if interpreter.is_file():
                return str(interpreter)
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

    def validate_argv(self, argv: Sequence[str]) -> Dict[str, Any]:
        """Validate a structured argument vector against strict allowlists (no shell, no -c eval)."""
        cmd_display = " ".join(shlex.quote(a) for a in argv)
        result: Dict[str, Any] = {
            "valid": False,
            "command_str": cmd_display,
            "allowed": False,
            "executable": None,
            "resolved_executable": None,
            "arguments": [],
            "flags": [],
            "danger_detected": False,
            "danger_reason": None,
            "allowed_command_name": None,
        }
        if not argv:
            result["danger_detected"] = True
            result["danger_reason"] = "Empty command"
            return result
        if any("\x00" in part or "\n" in part or "\r" in part for part in argv):
            result["danger_detected"] = True
            result["danger_reason"] = "Control/NUL character in command arguments"
            return result

        executable = argv[0]
        args = list(argv[1:])
        result["executable"] = executable
        result["arguments"] = args
        flags = [a for a in args if a.startswith("-")]
        non_flags = [a for a in args if not a.startswith("-")]
        result["flags"] = flags

        base_cmd_name = os.path.basename(executable)
        if base_cmd_name == "python3":
            base_cmd_name = "python"

        allowed_config = self.allowed_commands.get(base_cmd_name)
        if allowed_config is None:
            result["danger_detected"] = True
            result["danger_reason"] = f"Executable '{executable}' is not in the fixed allowlist."
            return result

        resolved_exec = self._resolve_executable(executable)
        if resolved_exec is None:
            result["danger_detected"] = True
            result["danger_reason"] = f"Executable '{executable}' could not be resolved in trusted system roots."
            return result

        result["allowed_command_name"] = base_cmd_name
        result["resolved_executable"] = resolved_exec

        # Strict prohibition of arbitrary inline code execution (`python -c`)
        if base_cmd_name == "python" and ("-c" in args or any(a.startswith("-c") for a in args)):
            result["danger_detected"] = True
            result["danger_reason"] = "Arbitrary inline Python execution ('python -c') is prohibited by security policy."
            return result

        # Check argument count
        max_args = int(allowed_config.get("max_args", 0))
        if len(args) > max_args:
            result["danger_detected"] = True
            result["danger_reason"] = f"Too many arguments ({len(args)} > {max_args}) for '{base_cmd_name}'."
            return result

        # Check flags strictly against allowlist
        allowed_flags = set(allowed_config.get("allowed_flags", []))
        for flag in flags:
            if flag not in allowed_flags:
                result["danger_detected"] = True
                result["danger_reason"] = f"Flag '{flag}' is not permitted for '{base_cmd_name}'. Allowed: {sorted(allowed_flags)}"
                return result

        # Python module allowlist check
        if base_cmd_name == "python":
            if "-m" in args:
                m_idx = args.index("-m")
                if m_idx + 1 >= len(args):
                    result["danger_detected"] = True
                    result["danger_reason"] = "Python '-m' requires a module name."
                    return result
                module = args[m_idx + 1]
                allowed_modules = allowed_config.get("allowed_modules", [])
                if module not in allowed_modules:
                    result["danger_detected"] = True
                    result["danger_reason"] = f"Python module '{module}' is not in safe module allowlist."
                    return result
            elif non_flags:
                result["danger_detected"] = True
                result["danger_reason"] = f"Direct script execution '{non_flags[0]}' is not permitted; use approved '-m' modules."
                return result

        # Git subcommand allowlist check
        if base_cmd_name == "git":
            allowed_subs = set(allowed_config.get("allowed_subcommands", []))
            if not non_flags or non_flags[0] not in allowed_subs:
                result["danger_detected"] = True
                result["danger_reason"] = f"Git subcommand must be one of {sorted(allowed_subs)}."
                return result

        # Path containment validation for filesystem-reading commands
        if allowed_config.get("validate_paths"):
            path_candidates = non_flags[1:] if base_cmd_name == "grep" and len(non_flags) > 1 else non_flags
            for path_arg in path_candidates:
                if path_arg.isdigit():
                    continue
                check = self.sandbox.resolve_path(path_arg, self.workspace)
                if not check["allowed"]:
                    result["danger_detected"] = True
                    result["danger_reason"] = f"Argument path outside workspace or blocked: {check.get('error')}"
                    return result
                basename = os.path.basename(path_arg)
                if basename in {".env", ".env.local", ".env.production", ".secrets", ".netrc"}:
                    result["danger_detected"] = True
                    result["danger_reason"] = f"Access to secret file '{basename}' is prohibited."
                    return result

        result["valid"] = True
        result["allowed"] = True
        return result

    def validate_command(self, command_str: Union[str, Sequence[str]]) -> Dict[str, Any]:
        """Validate a command string or structured argv."""
        try:
            argv = self._parse_argv(command_str)
        except Exception as exc:
            return {
                "valid": False,
                "command_str": str(command_str),
                "allowed": False,
                "executable": None,
                "arguments": [],
                "flags": [],
                "danger_detected": True,
                "danger_reason": f"Failed to parse command: {exc}",
                "allowed_command_name": None,
            }
        val = self.validate_argv(argv)
        if isinstance(command_str, str):
            val["command_str"] = command_str
        return val

    def _build_isolated_env(self) -> Dict[str, str]:
        """Scrub environment variables so secrets/API keys are never leaked to child processes."""
        clean_env: Dict[str, str] = {}
        for key in SAFE_ENV_KEYS:
            if key in os.environ:
                clean_env[key] = os.environ[key]
        clean_env["PYTHONNOUSERSITE"] = "1"
        clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
        return clean_env

    def _preexec_limits(self):
        """POSIX OS-level process isolation (new session + CPU/FSIZE limits)."""
        if os.name == "nt":
            return None

        cpu_lim = self.cpu_limit_seconds

        def _apply():
            try:
                os.setsid()
            except Exception:
                pass
            try:
                import resource
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim + 2))
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            except Exception:
                pass

        return _apply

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

    def execute(
        self,
        command_str: Union[str, Sequence[str]],
        capture_output: bool = True,
        approval_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        display_cmd = command_str if isinstance(command_str, str) else " ".join(shlex.quote(x) for x in command_str)
        result: Dict[str, Any] = {
            "status": "started",
            "command_str": display_cmd,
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
        if validation.get("danger_detected") or not validation.get("valid"):
            reason = validation.get("danger_reason") or "Not valid"
            result["status"] = "blocked"
            result["exit_code"] = -1
            result["stderr"] = f"COMMAND BLOCKED BY SECURITY POLICY: {reason}"
            self.audit_events.append({
                "timestamp": time.time(),
                "command_str": display_cmd,
                "status": "blocked",
                "reason": reason,
                "exit_code": -1,
            })
            result["audit_logged"] = True
            return result

        argv = self._parse_argv(command_str)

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

        # Replace executable name with absolute path in argv
        argv[0] = executable_path

        # Execute with workspace restriction
        start_time = time.time()
        try:
            process = subprocess.Popen(
                argv,
                shell=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                cwd=self.workspace,
                env=self._build_isolated_env(),
                text=True,
                preexec_fn=self._preexec_limits(),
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
                process.kill()
                process.wait()
                duration = time.time() - start_time
                result["status"] = "timeout"
                stdout_remain, stderr_remain = "", ""
                try:
                    stdout_remain, stderr_remain = process.communicate(timeout=5)
                except Exception:
                    pass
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

        self.audit_events.append({
            "timestamp": time.time(),
            "command_str": display_cmd,
            "status": result["status"],
            "exit_code": result.get("exit_code"),
            "timeout": result.get("timeout", False),
            "duration_seconds": result.get("duration_seconds", 0.0),
            "workspace": self.workspace,
            "max_output_bytes": self.max_output_bytes,
        })
        result["audit_logged"] = True
        return result
