#!/usr/bin/env python3
"""Agent framework: loop with limits, timeouts, and safe termination."""
from __future__ import annotations

import time
import logging
import copy
import hashlib
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List, Callable

from agent.core.task_state import MultiStepTaskState, TaskState
from agent.core.project_memory import ProjectMemory
from agent.core.audit_crypto import CryptographicAuditLogger
from agent.core.agent_state import AgentTask, AgentStatus, AgentContext
from agent.core.audit import AuditLogger
from agent.core.permission import PermissionEnforcer, PERMISSION_LEVELS
from agent.core.approval_system import ApprovalSystem
from agent.core.resource_limits import ResourceLimits
from agent.core.config import AGENT_AUTONOMOUS_EXECUTION, AGENT_MOCK_ONLY

# Phase 5 real execution imports (restricted, not autonomous)
try:
    from agent.core.real_file_tools import RealFileTools
    REAL_FILE_TOOLS_AVAILABLE = True
except ImportError:
    REAL_FILE_TOOLS_AVAILABLE = False

logger = logging.getLogger("agent.loop")


class AgentLoop:
    """Controls the agent execution cycle. Does NOT execute real tools in Phase 3 (framework only)."""

    def __init__(
        self,
        task: AgentTask,
        context: AgentContext,
        audit_logger: Optional[AuditLogger] = None,
        workspace_path: str = ".",
        permission_level: Optional[str] = None,
        approval_verifier: Optional[Callable[[Dict[str, Any], Dict[str, Any]], bool]] = None,
    ):
        self.task = task
        self.context = context
        self.audit = audit_logger or AuditLogger()
        self.enforcer = PermissionEnforcer(level=permission_level or task.permission_level)
        self.permissions = self.enforcer  # legacy alias used by ASCEND-5 callers
        self.approval_system = ApprovalSystem(receipt_verifier=approval_verifier)
        self._authorized_action_id: Optional[str] = None
        self.resource_limits = ResourceLimits(
            max_iterations=task.max_iterations,
            per_tool_timeout=30.0,
            overall_task_timeout=task.timeout_seconds,
            max_output_bytes=context.max_output_size_bytes,
        )
        self.start_time = time.time()
        self.iteration = 0
        self.workspace_path = workspace_path
        self.task_state = MultiStepTaskState(task_id=task.task_id, objective=task.objective)
        self.task_state.transition_to(TaskState.RECEIVED, "Task initialized")
        if hasattr(task, "multi_step_state") and task.multi_step_state:
            self.task_state.recover_from_state({"current_state": task.multi_step_state, "states_history": task.state_history})
        self.project_memory = ProjectMemory(memory_path=f".agent_memory/{task.task_id}_memory.json")
        self.real_file_tools = None
        # Phase 5 real restricted execution (not autonomous)
        if not AGENT_MOCK_ONLY and not task.mock_only and REAL_FILE_TOOLS_AVAILABLE:
            try:
                audit_for_real = CryptographicAuditLogger() if audit_logger is None else audit_logger
                self.real_file_tools = RealFileTools(
                    workspace_path=workspace_path,
                    permission_level=permission_level or task.permission_level,
                    audit_logger=audit_for_real,
                    approval_system=self.approval_system,
                )
            except Exception:
                self.real_file_tools = None

    def is_within_limits(self) -> bool:
        elapsed = time.time() - self.start_time
        return (self.iteration < self.task.max_iterations) and (elapsed < self.task.timeout_seconds)

    def _action_binding(self, description: str, details: Dict[str, Any]) -> Dict[str, Any]:
        command = details.get("command")
        description_lower = description.lower()
        if command in {"create_file", "edit_file"} or any(
            name in description_lower for name in ("create_file", "edit_file")
        ):
            operation = command or ("create_file" if "create_file" in description_lower else "edit_file")
            if self.real_file_tools is not None:
                return self.real_file_tools.build_file_write_binding(
                    operation,
                    details.get("path", ""),
                    content=details.get("content", ""),
                    old_text=details.get("old_text", ""),
                    new_text=details.get("new_text", ""),
                    task_id=self.task.task_id,
                )
            workspace = Path(self.workspace_path).resolve()
            raw_path = Path(details.get("path", ""))
            target = (raw_path if raw_path.is_absolute() else workspace / raw_path).resolve()
            if not target.is_relative_to(workspace):
                raise ValueError("Proposed file write escapes the workspace")
            binding = {
                "operation": operation,
                "workspace": str(workspace),
                "path": str(target),
                "permission_level": self.task.permission_level,
                "task_id": self.task.task_id,
            }
            if operation == "create_file":
                binding["content_sha256"] = hashlib.sha256(
                    details.get("content", "").encode("utf-8")
                ).hexdigest()
            else:
                binding["old_text_sha256"] = hashlib.sha256(
                    details.get("old_text", "").encode("utf-8")
                ).hexdigest()
                binding["new_text_sha256"] = hashlib.sha256(
                    details.get("new_text", "").encode("utf-8")
                ).hexdigest()
            return binding
        return {
            "task_id": self.task.task_id,
            "permission_level": self.task.permission_level,
            "workspace": str(Path(self.workspace_path).resolve()),
            "description": description,
            "details": copy.deepcopy(details),
        }

    def _action_operation(self, action: Dict[str, Any]) -> str:
        details = action.get("details", {})
        command = details.get("command") if isinstance(details, dict) else None
        if command in {"read_file", "list_directory", "search_files", "create_file", "edit_file"}:
            return command
        description = str(action.get("description", "")).lower()
        return next(
            (operation for operation in ("create_file", "edit_file", "read_file", "list_dir", "search")
             if operation in description),
            "",
        )

    def propose_action(self, description: str, details: Dict[str, Any] = None) -> Dict[str, Any]:
        # Step 1: proposal recorded in audit and task state
        action_details = copy.deepcopy(details or {})
        binding = self._action_binding(description, action_details)
        proposal = {
            "description": description,
            "details": action_details,
            "iteration": self.iteration,
        }
        approval_id = uuid.uuid4().hex
        proposal["approval_id"] = approval_id
        proposal["approval_binding"] = binding
        self.approval_system.request_approval(
            approval_id,
            description,
            self.task.permission_level,
            "External approval required before execution",
            action_binding=binding,
        )
        self.task.proposed_action = proposal
        self.task.add_audit("propose_action", proposal)
        self.task.status = AgentStatus.PROPOSED
        self.task_state.transition_to(TaskState.PLANNING, "Action proposed")
        return {"status": "proposed", "action": proposal, "requires_authorization": True}

    def authorize_action(
        self,
        approval_receipt: Optional[Dict[str, Any]] = None,
        note: str = "",
        approval: Optional[bool] = None,
        approved_by: Optional[str] = None,
        auth_token: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # CRITICAL: never authorize any action while autonomous execution is enabled.
        if AGENT_AUTONOMOUS_EXECUTION:
            raise RuntimeError(
                "AGENT_AUTONOMOUS_EXECUTION is enabled but must remain False for security. "
                "Real execution requires explicit user authorization per action."
            )
        if approval is not None and (
            approval is False
            or not isinstance(approval_receipt, dict)
            or self.approval_system.receipt_verifier is None
        ):
            # Legacy boolean/principal compatibility: accept the keywords so old
            # callers get an explicit denial instead of TypeError, but never treat
            # a bare boolean or a caller-supplied principal as external approval.
            # The signed-token path below is the only legacy-style alternative:
            # it still requires a verified HMAC token bound to this proposal.
            if not (approval is True and auth_token is not None and approved_by):
                self.task.status = AgentStatus.STOPPED
                reason = (
                    "A bare approval boolean or caller-supplied principal cannot authorize an action; "
                    "a verified external approval receipt or signed HMAC approval token is required"
                )
                self.task.error_message = f"Action not authorized: {reason}"
                self.task.add_audit("authorize_denied", {"note": reason, "approved_by": approved_by})
                return {"status": "denied", "reason": reason}
        proposal = self.task.proposed_action
        if proposal is None:
            self.task.status = AgentStatus.STOPPED
            reason = note or "A verified external approval receipt is required"
            self.task.error_message = f"Action not authorized: {reason}"
            self.task.add_audit("authorize_denied", {"note": reason})
            return {"status": "denied", "reason": reason}
        approval_id = proposal.get("approval_id")
        if not approval_id:
            return {"status": "denied", "reason": "Proposal has no approval request"}
        action_binding = self._action_binding(proposal["description"], proposal["details"])
        if action_binding != proposal.get("approval_binding"):
            return {"status": "denied", "reason": "Proposed action changed after approval was requested"}
        if auth_token is not None and approved_by:
            if approval_receipt is not None:
                return {"status": "denied", "reason": "Provide either an approval receipt or a signed token, not both"}
            approval_result = self.approval_system.approve_action(
                approval_id, approved_by, note, auth_token=auth_token
            )
            if not approval_result["approved"]:
                return {"status": "denied", "reason": approval_result["reason"]}
            if not self.approval_system.verify_approval(approval_id, action_binding):
                return {"status": "denied", "reason": "Approval is not bound to this exact action"}
            self.task.authorized_action = copy.deepcopy(proposal)
            self._authorized_action_id = approval_id
            self.task.status = AgentStatus.AUTHORIZED
            self.task.add_audit("authorize_granted", {"note": note, "action": self.task.authorized_action})
            self.task_state.transition_to(TaskState.EXECUTING, f"Authorized: {note}")
            return {"status": "authorized", "action": self.task.authorized_action}
        if not isinstance(approval_receipt, dict):
            self.task.status = AgentStatus.STOPPED
            reason = note or "A verified external approval receipt is required"
            self.task.error_message = f"Action not authorized: {reason}"
            self.task.add_audit("authorize_denied", {"note": reason})
            return {"status": "denied", "reason": reason}
        if approval_receipt.get("action_id") != approval_id:
            return {"status": "denied", "reason": "Approval receipt does not identify the proposed action"}
        action_binding = self._action_binding(proposal["description"], proposal["details"])
        if action_binding != proposal.get("approval_binding"):
            return {"status": "denied", "reason": "Proposed action changed after approval was requested"}
        approval_result = self.approval_system.approve_action(
            approval_id,
            approval_receipt,
            note,
        )
        if not approval_result["approved"]:
            return {"status": "denied", "reason": approval_result["reason"]}
        if not self.approval_system.verify_approval(approval_id, action_binding):
            return {"status": "denied", "reason": "Approval is not bound to this exact action"}
        self.task.authorized_action = copy.deepcopy(proposal)
        self._authorized_action_id = approval_id
        self.task.status = AgentStatus.AUTHORIZED
        self.task.add_audit("authorize_granted", {"note": note, "action": self.task.authorized_action})
        self.task_state.transition_to(TaskState.EXECUTING, f"Authorized: {note}")
        return {"status": "authorized", "action": self.task.authorized_action}

    def execute_action(self, mock_only: bool = True) -> Dict[str, Any]:
        # CRITICAL: AGENT_AUTONOMOUS_EXECUTION must remain False - no autonomous execution allowed
        if AGENT_AUTONOMOUS_EXECUTION:
            raise RuntimeError("AGENT_AUTONOMOUS_EXECUTION is enabled but must remain False for security. Real execution requires explicit user authorization per action.")
        mock_only = mock_only or AGENT_MOCK_ONLY
        action = self.task.authorized_action or self.task.proposed_action
        if action is None:
            return {"status": "error", "message": "No authorized action to execute"}
        self.task.status = AgentStatus.EXECUTING
        self.task.add_audit("execute_start", {"action_description": action.get("description", "unknown")})
        self.task_state.transition_to(TaskState.EXECUTING, "Execution started")

        if not mock_only and self.task.mock_only is False:
            # Real execution: must have authorization and security checks
            proposal = self.task.proposed_action
            if (
                not self.task.authorized_action
                or not proposal
                or not self._authorized_action_id
                or self.task.authorized_action != proposal
            ):
                result = {
                    "executed": False,
                    "executed_action": action,
                    "execution_result": {"status": "denied", "reason": "No authorization"},
                    "mock_execution_note": "No authorization found; execution blocked.",
                    "permission_level": self.task.permission_level,
                    "iteration": self.iteration,
                }
                self.audit.log("execute_blocked", {"reason": "No authorization", "action": action.get("description", "unknown")})
                self.task.result = result
                self.task.add_audit("execute_complete", {"mock_only": True, "result_summary": "Blocked (no authorization)"})
                self.task.status = AgentStatus.EXECUTED
                return result
            current_binding = self._action_binding(
                proposal["description"],
                proposal["details"],
            )
            if (
                self.task.authorized_action != proposal
                or current_binding != proposal.get("approval_binding")
                or not self.approval_system.verify_approval(
                    self._authorized_action_id,
                    current_binding,
                )
            ):
                result = {
                    "executed": False,
                    "executed_action": action,
                    "execution_result": {"status": "denied", "reason": "Approval binding changed or is no longer valid"},
                    "mock_execution_note": "Approval binding changed or is no longer valid; execution blocked.",
                    "permission_level": self.task.permission_level,
                    "iteration": self.iteration,
                }
                self.task.result = result
                self.task.add_audit("execute_blocked", {"reason": "Approval binding mismatch"})
                self.task.status = AgentStatus.STOPPED
                return result

        # Real restricted execution (Phase 5)
        # CRITICAL: AGENT_AUTONOMOUS_EXECUTION must remain False - no autonomous real execution allowed
        if AGENT_AUTONOMOUS_EXECUTION:
            raise RuntimeError("AGENT_AUTONOMOUS_EXECUTION is enabled but must remain False for security. Real execution requires explicit user authorization per action.")

        if not mock_only and not self.task.mock_only and REAL_FILE_TOOLS_AVAILABLE and self.real_file_tools is not None:
            # Check resource limits before execution
            if not self.is_within_limits():
                result = {
                    "executed": False,
                    "executed_action": action,
                    "status": "timeout_or_limit",
                    "message": "Agent loop exceeded time or iteration limit.",
                    "permission_level": self.task.permission_level,
                    "iteration": self.iteration,
                    "mock_execution_note": None,
                }
                self.task.result = result
                self.task.add_audit("execute_blocked", {"reason": "Resource limit exceeded", "action": action.get("description", "unknown")})
                self.task.status = AgentStatus.TIMEOUT if (time.time() - self.start_time) >= self.task.timeout_seconds else AgentStatus.STOPPED
                return result

            action_description = action.get("description", "")
            details = action.get("details", {})
            operation = self._action_operation(action)
            permission_tool = {
                "list_directory": "list_dir",
                "list_dir": "list_dir",
                "search_files": "search_project",
                "search": "search_project",
            }.get(operation, operation)
            executed_result = None
            if operation not in {"read_file", "list_directory", "list_dir", "search_files", "search", "create_file", "edit_file"}:
                executed_result = {
                    "executed": False,
                    "status": "unsupported",
                    "message": f"Real execution not supported for action: {action_description}",
                    "allowed": False,
                }
            elif not self.enforcer.is_tool_allowed(permission_tool, self.context):
                executed_result = {
                    "executed": False,
                    "status": "denied",
                    "message": f"Permission denied for action: {permission_tool}",
                    "allowed": False,
                }
            elif operation == "read_file":
                path = details.get("path", ".")
                if self.approval_system.consume_approval(self._authorized_action_id, current_binding):
                    executed_result = self.real_file_tools.read_file(path)
                else:
                    executed_result = {"status": "denied", "reason": "Approval receipt was already consumed or invalid"}
            elif operation in {"list_directory", "list_dir"}:
                path = details.get("path", ".")
                if self.approval_system.consume_approval(self._authorized_action_id, current_binding):
                    executed_result = self.real_file_tools.list_directory(path)
                else:
                    executed_result = {"status": "denied", "reason": "Approval receipt was already consumed or invalid"}
            elif operation in {"search_files", "search"}:
                workspace = details.get("workspace", ".")
                pattern = details.get("pattern", "")
                if self.approval_system.consume_approval(self._authorized_action_id, current_binding):
                    executed_result = self.real_file_tools.search_files(workspace, pattern)
                else:
                    executed_result = {"status": "denied", "reason": "Approval receipt was already consumed or invalid"}
            elif operation == "create_file":
                path = details.get("path", "")
                content = details.get("content", "")
                executed_result = self.real_file_tools.create_file(
                    path,
                    content,
                    requires_approval=True,
                    approval_id=self._authorized_action_id,
                    action_binding=current_binding,
                )
            elif operation == "edit_file":
                path = details.get("path", "")
                old_text = details.get("old_text", "")
                new_text = details.get("new_text", "")
                executed_result = self.real_file_tools.edit_file(
                    path,
                    old_text,
                    new_text,
                    requires_approval=True,
                    approval_id=self._authorized_action_id,
                    action_binding=current_binding,
                )

            # Build result from real execution or mock
            if executed_result is not None:
                # If real execution succeeded and result has real data
                is_real_result = executed_result.get("status") == "success" or executed_result.get("content") is not None
                result = {
                    "executed": is_real_result,
                    "executed_action": action,
                    "execution_result": executed_result,
                    "mock_execution_note": None,
                    "permission_level": self.task.permission_level,
                    "iteration": self.iteration,
                    "real_execution": is_real_result,
                }
                self.task.executed_action = action
                self.task.result = result
                self.audit.log("execute_complete", {
                    "real_execution": is_real_result,
                    "result_summary": executed_result.get("status", "unknown"),
                    "permission_level": self.task.permission_level,
                    "audit_entries_before": len(self.task.audit_log),
                })
            else:
                # Fall back to mock for unsupported actions
                result = {
                    "executed": False,
                    "executed_action": action,
                    "mock_execution_note": "Phase 5 real restricted execution: action not supported by real tool layer; blocked.",
                    "permission_level": self.task.permission_level,
                    "iteration": self.iteration,
                    "real_execution": False,
                }
                self.audit.log("execute_complete", {"mock_only": True, "result_summary": "Mock (unsupported real action)"})
            self.task.status = AgentStatus.EXECUTED
            return result
        else:
            result = {
                "executed": False,
                "executed_action": action,
                "mock_execution_note": "Mock execution only; real execution is disabled or not authorized.",
                "permission_level": self.task.permission_level,
                "iteration": self.iteration,
            }
            self.task.result = result
            self.task.add_audit("execute_complete", {"mock_only": mock_only, "result_summary": "Mock execution"})
            self.task.status = AgentStatus.EXECUTED
            return result

    def verify_result(self, expected_result_description: Optional[str] = None) -> Dict[str, Any]:
        if self.task.result is None:
            return {"status": "verification_failed", "reason": "No execution result to verify"}
        events = [e["event"] for e in self.task.audit_log]
        required_sequence = ["propose_action", "authorize_granted", "execute_start", "execute_complete"]
        missing = [e for e in required_sequence if e not in events]
        # Phase 5 real verification: check whether result indicates actual execution
        result_data = self.task.result or {}
        real_execution_occurred = result_data.get("real_execution", False)
        real_result_available = result_data.get("execution_result") is not None and isinstance(result_data.get("execution_result"), dict)
        execution_status = result_data.get("execution_result", {}).get("status") if isinstance(result_data.get("execution_result"), dict) else None
        real_success = execution_status == "success" if execution_status else False
        # Verify that if real execution was claimed, audit shows it and result is real (not mock-only with fake claim)
        mock_only_claimed = result_data.get("mock_execution_note") is not None
        verified_real = False
        if real_execution_occurred:
            verified_real = (
                not mock_only_claimed
                and real_result_available
                and len(events) >= len(required_sequence)
            )
        # If mock-only, verify is true if sequence complete and safeguards intact
        verification = {
            "verified": (len(missing) == 0) and ((verified_real) or (not real_execution_occurred and self.task.status == AgentStatus.EXECUTED)),
            "missing_events": missing,
            "audit_entries": len(self.task.audit_log),
            "iteration_at_completion": self.iteration,
            "expected_result_description": expected_result_description,
            "verified_result": {
                "execution_was_real": verified_real and real_execution_occurred,
                "execution_was_mock_only": mock_only_claimed,
                "audit_complete": len(missing) == 0,
                "safeguards_intact": len(missing) == 0,
                "real_success": real_success,
                "execution_status": execution_status,
                "real_execution_occurred": real_execution_occurred,
                "result_data_keys": list(result_data.keys()) if isinstance(result_data, dict) else [],
            },
        }
        self.task.verified_result = verification["verified_result"]
        self.task.status = AgentStatus.VERIFIED if verification["verified"] else AgentStatus.FAILED
        self.task.add_audit("verify_result", verification)
        final_state = TaskState.COMPLETED if verification["verified"] else TaskState.FAILED
        self.task_state.transition_to(final_state, f"Verification: verified={verification['verified']}")
        self.task.multi_step_state = self.task_state.current_state.value
        self.task.state_history = [e["to_state"] for e in self.task_state.states_history]
        return verification

    def step(self) -> Dict[str, Any]:
        # One full agent cycle (propose, authorize mock, execute mock, verify mock)
        if not self.is_within_limits():
            self.task.status = AgentStatus.TIMEOUT if (time.time() - self.start_time) >= self.task.timeout_seconds else AgentStatus.STOPPED
            self.task.error_message = "Iteration or timeout limit reached."
            self.task.add_audit("loop_terminated", {"reason": self.task.status.value, "iteration": self.iteration, "elapsed": time.time() - self.start_time})
            return {"status": self.task.status.value, "iteration": self.iteration, "limit_reached": True}
        self.iteration += 1
        # Phase 3 framework: propose a mock action for architecture verification
        proposal = self.propose_action(description="Framework verification step (Phase 3 — mock/stub only; no real execution)", details={"mock": True, "framework_phase": 3})
        self.task.authorized_action = copy.deepcopy(proposal["action"])
        self.task.status = AgentStatus.AUTHORIZED
        self.task.add_audit("authorize_granted", {"mock_only": True, "action": self.task.authorized_action})
        authorization = {"status": "authorized", "mock_only": True}
        # Execute mock (no real autonomous operation performed)
        execution = self.execute_action(mock_only=True)
        # Verify mock result (confirms no unauthorized modifications or real execution occurred)
        verification = self.verify_result(expected_result_description="Mock framework result with no real execution")
        return {
            "status": self.task.status.value,
            "iteration": self.iteration,
            "proposed": proposal,
            "authorized": authorization,
            "executed": execution,
            "verified": verification,
            "task_summary": self.task.to_dict(),
        }
