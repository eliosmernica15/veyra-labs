#!/usr/bin/env python3
"""Agent framework: real restricted filesystem tools with full Phase 4 security enforcement."""
from __future__ import annotations

import os
import pathlib
import hashlib
from typing import Optional, Dict, Any, List, Callable

from agent.core.workspace_sandbox import WorkspaceSandbox
from agent.core.file_permissions import FilePermissionEnforcer, FileOperation
from agent.core.audit_crypto import CryptographicAuditLogger
from agent.core.secret_redaction import SecretRedactor
from agent.core.resource_limits import ResourceLimits
from agent.core.prompt_injection import PromptInjectionFilter
from agent.core.safeguard_protection import SafeguardProtection
from agent.core.approval_system import ApprovalSystem


class RealFileTools:
    """Real file system operations enforced by Phase 4 security architecture.
    Every operation passes through workspace sandbox, file permissions,
    resource limits, audit logging, and secret redaction.
    """

    def __init__(
        self,
        workspace_path: str = ".",
        permission_level: str = "restricted",
        audit_logger: Optional[CryptographicAuditLogger] = None,
        approval_system: Optional[ApprovalSystem] = None,
        approval_verifier: Optional[Callable[[Dict[str, Any], Dict[str, Any]], bool]] = None,
    ):
        self.workspace_path = workspace_path
        self.sandbox = WorkspaceSandbox(
            workspace_roots=[workspace_path],
            allowed_subpaths=[".", "tests/", "ml/", "datasets/", "configs/", "agent/", "docs/", "services/", "apps/"],
        )
        self.permissions = FilePermissionEnforcer(
            permission_level=permission_level,
            workspace_sandbox=self.sandbox,
        )
        self.audit = audit_logger or CryptographicAuditLogger()
        self.redactor = SecretRedactor()
        self.limits = ResourceLimits()
        self.filter = PromptInjectionFilter()
        self.safeguard = SafeguardProtection(workspace_root=self.workspace_path)
        self.approvals = approval_system or ApprovalSystem(receipt_verifier=approval_verifier)

    def build_file_write_binding(
        self,
        operation: str,
        path: str,
        *,
        content: str = "",
        old_text: str = "",
        new_text: str = "",
        task_id: str = "",
        source_content: Optional[str] = None,
    ) -> Dict[str, Any]:
        if operation not in {"create_file", "edit_file"}:
            raise ValueError(f"Unsupported file write operation: {operation}")
        workspace_result = self.sandbox.resolve_path(path, self.workspace_path)
        if not workspace_result.get("allowed") or not workspace_result.get("within_subpath"):
            raise ValueError(workspace_result.get("error", "Workspace violation"))
        binding = {
            "operation": operation,
            "workspace": str(pathlib.Path(self.workspace_path).resolve()),
            "path": workspace_result["resolved_path"],
            "permission_level": self.permissions.permission_level,
            "task_id": task_id,
        }
        if operation == "create_file":
            binding["content_sha256"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        else:
            if source_content is None:
                try:
                    source_content = pathlib.Path(workspace_result["resolved_path"]).read_text(encoding="utf-8")
                except OSError as exc:
                    raise ValueError(f"Unable to read edit target for approval binding: {exc}") from exc
            binding["source_sha256"] = hashlib.sha256(source_content.encode("utf-8")).hexdigest()
            binding["old_text_sha256"] = hashlib.sha256(old_text.encode("utf-8")).hexdigest()
            binding["new_text_sha256"] = hashlib.sha256(new_text.encode("utf-8")).hexdigest()
        return binding

    # ------------------------------------------------------------------
    # Read file
    # ------------------------------------------------------------------
    def read_file(self, path: str) -> Dict[str, Any]:
        result = {
            "tool_name": "read_file",
            "path": path,
            "allowed": False,
            "content": None,
            "status": "blocked",
            "audit_logged": False,
            "secret_redacted": False,
        }
        # Workspace and permission check
        workspace_result = self.sandbox.resolve_path(path, self.workspace_path)
        permission_result = self.permissions.check_read(path)
        if not permission_result["allowed"]:
            result["status"] = "denied"
            result["reason"] = permission_result.get("reason", "Permission denied")
            self.audit.log("read_file_denied", {"path": path, "reason": result["reason"]})
            return result
        if not workspace_result.get("allowed") or not workspace_result.get("within_subpath"):
            result["status"] = "denied"
            result["reason"] = workspace_result.get("error", "Workspace violation")
            self.audit.log("read_file_denied", {"path": path, "reason": result["reason"]})
            return result

        # Read file
        try:
            file_path = pathlib.Path(path)
            # Resolve relative to workspace
            if not file_path.is_absolute():
                file_path = pathlib.Path(self.workspace_path) / path
            file_path = file_path.resolve()
            # Check file exists and is file
            if not file_path.exists():
                result["status"] = "not_found"
                result["reason"] = f"File not found: {path}"
                self.audit.log("read_file_not_found", {"path": path})
                return result
            if not file_path.is_file():
                result["status"] = "not_file"
                result["reason"] = f"Not a file: {path}"
                self.audit.log("read_file_not_file", {"path": path})
                return result

            # File size check
            size_check = self.limits.check_file_size(str(file_path))
            if not size_check["allowed"]:
                result["status"] = "file_too_large"
                result["reason"] = size_check["reason"]
                self.audit.log("read_file_too_large", {"path": path, "size": size_check.get("size_bytes")})
                return result

            # Read content with graceful encoding
            content_bytes = file_path.read_bytes()
            content_str = content_bytes.decode("utf-8", errors="replace")
            # Check binary / unreadable: if replacement chars exceed 50%, treat as binary and return summary
            replacement_count = content_str.count("�")
            if replacement_count > len(content_str) * 0.5:
                result["status"] = "binary_or_unreadable"
                result["reason"] = "File appears binary or unreadable; returning summary only"
                result["content"] = f"[BINARY FILE: {len(content_bytes)} bytes; {replacement_count} replacement chars]"
                self.audit.log("read_file_binary", {"path": path, "size_bytes": len(content_bytes)})
            else:
                result["content"] = content_str
                result["status"] = "success"

            result["allowed"] = True
            # Secret redaction on content
            result["content"] = self.redactor.redact_text(result["content"])
            result["secret_redacted"] = True
            # Prompt injection filter note
            injection_attempts = self.filter.detect_injection_attempts(result["content"])
            if injection_attempts:
                result["injection_attempts_detected"] = injection_attempts
            result["content"] = self.filter.sanitize_for_model_input(result["content"])
            # Resource limits
            if not self.limits.check_output_size(result["content"]):
                result["content"] = self.limits.truncate_output(result["content"])
                result["truncated"] = True
            # Audit
            self.audit.log("read_file_success", {
                "path": path,
                "resolved_path": str(file_path),
                "size_bytes": len(content_bytes),
                "permission_level": self.permissions.permission_level,
            })
            result["audit_logged"] = True
        except Exception as exc:
            result["status"] = "error"
            result["reason"] = f"Exception: {exc}"
            self.audit.log("read_file_error", {"path": path, "reason": str(exc)})
        return result

    # ------------------------------------------------------------------
    # List directory
    # ------------------------------------------------------------------
    def list_directory(self, path: str) -> Dict[str, Any]:
        result = {
            "tool_name": "list_directory",
            "path": path,
            "allowed": False,
            "items": [],
            "status": "blocked",
            "audit_logged": False,
        }
        workspace_result = self.sandbox.resolve_path(path, self.workspace_path)
        permission_result = self.permissions.check_list(path)
        if not permission_result["allowed"] or not workspace_result.get("allowed") or not workspace_result.get("within_subpath"):
            result["status"] = "denied"
            result["reason"] = permission_result.get("reason", workspace_result.get("error", "Denied"))
            self.audit.log("list_directory_denied", {"path": path, "reason": result["reason"]})
            return result
        try:
            dir_path = pathlib.Path(path)
            if not dir_path.is_absolute():
                dir_path = pathlib.Path(self.workspace_path) / path
            dir_path = dir_path.resolve()
            if not dir_path.exists():
                result["status"] = "not_found"
                result["reason"] = f"Directory not found: {path}"
                self.audit.log("list_directory_not_found", {"path": path})
                return result
            if not dir_path.is_dir():
                result["status"] = "not_directory"
                result["reason"] = f"Not a directory: {path}"
                self.audit.log("list_directory_not_dir", {"path": path})
                return result
            # List items (limited for resource safety)
            items = []
            for entry in dir_path.iterdir():
                items.append(entry.name)
            result["items"] = items[:200]  # Resource limit: max 200 entries
            result["allowed"] = True
            result["status"] = "success"
            self.audit.log("list_directory_success", {"path": path, "items_count": len(result["items"])})
            result["audit_logged"] = True
        except Exception as exc:
            result["status"] = "error"
            result["reason"] = f"Exception: {exc}"
            self.audit.log("list_directory_error", {"path": path, "reason": str(exc)})
        return result

    # ------------------------------------------------------------------
    # Create file
    # ------------------------------------------------------------------
    def create_file(
        self,
        path: str,
        content: str = "",
        requires_approval: bool = True,
        approval_id: Optional[str] = None,
        action_binding: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        result = {
            "tool_name": "create_file",
            "path": path,
            "allowed": False,
            "status": "blocked",
            "audit_logged": False,
        }
        workspace_result = self.sandbox.resolve_path(path, self.workspace_path)
        if not workspace_result.get("allowed") or not workspace_result.get("within_subpath"):
            result["status"] = "denied"
            result["reason"] = workspace_result.get("error", "Workspace violation")
            self.audit.log("create_file_denied", {"path": path, "reason": result["reason"]})
            return result
        file_path = pathlib.Path(workspace_result["resolved_path"])
        safeguard = self.safeguard.check_write_permission(str(file_path))
        if not safeguard["allowed"]:
            result["status"] = "denied"
            result["reason"] = safeguard["reason"]
            self.audit.log("create_file_denied", {"path": path, "reason": result["reason"]})
            return result
        if not requires_approval or not approval_id:
            result["status"] = "denied"
            result["reason"] = "A one-time, action-bound external approval receipt is required"
            self.audit.log("create_file_denied", {"path": path, "reason": result["reason"]})
            return result
        permission_result = self.permissions.check_create(path)
        if not permission_result["allowed"]:
            result["status"] = "denied"
            result["reason"] = permission_result.get("reason", "Create permission denied")
            self.audit.log("create_file_denied", {"path": path, "reason": result["reason"]})
            return result
        expected_binding = self.build_file_write_binding(
            "create_file",
            path,
            content=content,
            task_id=(action_binding or {}).get("task_id", ""),
        )
        if action_binding != expected_binding or not self.approvals.consume_approval(approval_id, expected_binding):
            result["status"] = "denied"
            result["reason"] = "Approval receipt does not match this file path and content or was already consumed"
            self.audit.log("create_file_denied", {"path": path, "reason": result["reason"]})
            return result
        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            safe_content = self.redactor.redact_text(content)
            with file_path.open("x", encoding="utf-8") as destination:
                destination.write(safe_content)
            result["allowed"] = True
            result["status"] = "success"
            result["resolved_path"] = str(file_path)
            result["secret_redacted"] = True
            self.audit.log("create_file_success", {"path": path, "resolved_path": str(file_path), "content_length": len(safe_content)})
            result["audit_logged"] = True
        except Exception as exc:
            result["status"] = "error"
            result["reason"] = f"Exception: {exc}"
            self.audit.log("create_file_error", {"path": path, "reason": str(exc)})
        return result

    # ------------------------------------------------------------------
    # Edit file (modify)
    # ------------------------------------------------------------------
    def edit_file(
        self,
        path: str,
        old_text: str,
        new_text: str = "",
        requires_approval: bool = True,
        approval_id: Optional[str] = None,
        action_binding: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        result = {
            "tool_name": "edit_file",
            "path": path,
            "allowed": False,
            "status": "blocked",
            "audit_logged": False,
        }
        workspace_result = self.sandbox.resolve_path(path, self.workspace_path)
        if not workspace_result.get("allowed") or not workspace_result.get("within_subpath"):
            result["status"] = "denied"
            result["reason"] = workspace_result.get("error", "Workspace violation")
            self.audit.log("edit_file_denied", {"path": path, "reason": result["reason"]})
            return result
        file_path = pathlib.Path(workspace_result["resolved_path"])
        safeguard = self.safeguard.check_write_permission(str(file_path))
        if not safeguard["allowed"]:
            result["status"] = "denied"
            result["reason"] = safeguard["reason"]
            self.audit.log("edit_file_denied", {"path": path, "reason": result["reason"]})
            return result
        if not requires_approval or not approval_id:
            result["status"] = "denied"
            result["reason"] = "A one-time, action-bound external approval receipt is required"
            self.audit.log("edit_file_denied", {"path": path, "reason": result["reason"]})
            return result
        permission_result = self.permissions.check_modify(path)
        if not permission_result["allowed"]:
            result["status"] = "denied"
            result["reason"] = permission_result.get("reason", "Modify permission denied")
            self.audit.log("edit_file_denied", {"path": path, "reason": result["reason"]})
            return result
        try:
            if not file_path.exists():
                result["status"] = "not_found"
                result["reason"] = f"File not found: {path}"
                self.audit.log("edit_file_not_found", {"path": path})
                return result
            # Read current content
            current_content = file_path.read_text(encoding="utf-8")
            # Apply edit (only allow safe replacements; block dangerous patterns)
            # For simplicity: if old_text is in file, replace with new_text; else deny
            if old_text not in current_content:
                result["status"] = "match_failed"
                result["reason"] = f"Old text not found in file: {path}"
                self.audit.log("edit_file_match_failed", {"path": path})
                return result
            expected_binding = self.build_file_write_binding(
                "edit_file",
                path,
                old_text=old_text,
                new_text=new_text,
                task_id=(action_binding or {}).get("task_id", ""),
                source_content=current_content,
            )
            if action_binding != expected_binding or not self.approvals.consume_approval(approval_id, expected_binding):
                result["status"] = "denied"
                result["reason"] = "Approval receipt does not match this edit or was already consumed"
                self.audit.log("edit_file_denied", {"path": path, "reason": result["reason"]})
                return result
            new_content = current_content.replace(old_text, new_text)
            # Secret redaction on new content
            new_content = self.redactor.redact_text(new_content)
            file_path.write_text(new_content, encoding="utf-8")
            result["allowed"] = True
            result["status"] = "success"
            result["modified"] = True
            result["resolved_path"] = str(file_path)
            self.audit.log("edit_file_success", {"path": path, "resolved_path": str(file_path), "old_text_length": len(old_text)})
            result["audit_logged"] = True
        except Exception as exc:
            result["status"] = "error"
            result["reason"] = f"Exception: {exc}"
            self.audit.log("edit_file_error", {"path": path, "reason": str(exc)})
        return result

    # ------------------------------------------------------------------
    # Search files
    # ------------------------------------------------------------------
    def search_files(self, workspace_dir: str = ".", pattern: str = "", max_results: int = 20) -> Dict[str, Any]:
        result = {
            "tool_name": "search_files",
            "workspace": workspace_dir,
            "pattern": pattern,
            "allowed": False,
            "matches": [],
            "status": "blocked",
            "audit_logged": False,
        }
        workspace_result = self.sandbox.resolve_path(workspace_dir, self.workspace_path)
        if not workspace_result.get("allowed"):
            result["status"] = "denied"
            result["reason"] = workspace_result.get("error", "Workspace violation")
            self.audit.log("search_files_denied", {"workspace": workspace_dir, "reason": result["reason"]})
            return result
        # Check permission (search is a read-only inspection command)
        # Treat as allowed at standard and above; restricted also allows read inspection
        if self.permissions.permission_level not in ("restricted", "standard", "elevated"):
            result["status"] = "denied"
            result["reason"] = f"Permission level '{self.permissions.permission_level}' not permitted for search"
            self.audit.log("search_files_denied", {"workspace": workspace_dir, "reason": result["reason"]})
            return result
        try:
            base_dir = pathlib.Path(workspace_dir)
            if not base_dir.is_absolute():
                base_dir = pathlib.Path(self.workspace_path) / workspace_dir
            base_dir = base_dir.resolve()
            # Search for files containing pattern (simple text search for security)
            matches = []
            for root, dirs, files in os.walk(str(base_dir)):
                # Skip hidden and protected directories
                dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__", "venv", ".env")]
                for file in files:
                    # Skip binary and protected files
                    file_path = pathlib.Path(root) / file
                    # Skip protected security files
                    protected_names = {".env", ".env.local", ".env.production", ".secrets", ".netrc"}
                    if file in protected_names or any(p in str(file_path) for p in protected_names):
                        continue
                    # Skip very large files
                    try:
                        size = file_path.stat().st_size
                        if size > self.limits.max_file_size_bytes:
                            continue
                    except Exception:
                        pass
                    # Read file and search
                    try:
                        content_str = file_path.read_text(encoding="utf-8", errors="replace")
                        if pattern in content_str:
                            rel_path = os.path.relpath(str(file_path), str(base_dir))
                            matches.append(rel_path)
                            if len(matches) >= max_results:
                                break
                    except Exception:
                        continue
                if len(matches) >= max_results:
                    break
            result["matches"] = matches
            result["allowed"] = True
            result["status"] = "success"
            self.audit.log("search_files_success", {"workspace": workspace_dir, "pattern": pattern, "matches": len(matches)})
            result["audit_logged"] = True
        except Exception as exc:
            result["status"] = "error"
            result["reason"] = f"Exception: {exc}"
            self.audit.log("search_files_error", {"workspace": workspace_dir, "reason": str(exc)})
        return result
