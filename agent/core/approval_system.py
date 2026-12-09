#!/usr/bin/env python3
"""Agent framework: approval system for high-impact actions with explicit user authorization."""
from __future__ import annotations

from typing import Callable, Dict, Any, Optional, List
from enum import Enum
import time
import hashlib
import json
import copy
import threading


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
    AUTO_DENIED = "auto_denied"


class ApprovalSystem:
    """Explicit approval mechanism for high-impact agent actions.

    The agent must NOT be able to approve its own high-impact actions.
    Approval must come from an external/user-controlled mechanism.
    """

    def __init__(
        self,
        approval_timeout_seconds: float = 300.0,
        receipt_verifier: Optional[Callable[[Dict[str, Any], Dict[str, Any]], bool]] = None,
    ):
        self._approvals: Dict[str, Dict[str, Any]] = {}
        self.approval_timeout_seconds = approval_timeout_seconds
        self.receipt_verifier = receipt_verifier
        self._lock = threading.RLock()
        # Protection: approval system must be protected from agent modification
        self._protected_keys = {"approval_timeout_seconds", "approvals"}

    @property
    def approvals(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._approvals)

    def request_approval(
        self,
        action_id: str,
        action_description: str,
        permission_level: str,
        reason: str = "",
        action_binding: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create an approval request. Does NOT auto-approve."""
        if not action_id:
            raise ValueError("action_id must not be empty")
        with self._lock:
            if action_id in self.approvals:
                raise ValueError(f"Approval request '{action_id}' already exists")
        binding = copy.deepcopy(action_binding or {})
        canonical_binding = json.dumps(binding, sort_keys=True, separators=(",", ":"), default=str)
        binding_hash = hashlib.sha256(canonical_binding.encode("utf-8")).hexdigest()
        request = {
            "action_id": action_id,
            "action_description": action_description,
            "permission_level": permission_level,
            "reason": reason,
            "action_binding": binding,
            "binding_hash": binding_hash,
            "consumed": False,
            "status": ApprovalStatus.PENDING.value,
            "requested_at": time.time(),
            "approved_by": None,
            "denied_by": None,
            "approval_note": None,
        }
        with self._lock:
            if action_id in self._approvals:
                raise ValueError(f"Approval request '{action_id}' already exists")
            self._approvals[action_id] = request
        return {
            "approval_id": action_id,
            "status": ApprovalStatus.PENDING.value,
            "requires_approval": True,
            "auto_approved": False,
            "message": f"Approval required for action '{action_description}' at permission level '{permission_level}'.",
        }

    def approve_action(
        self,
        action_id: str,
        receipt: Optional[Dict[str, Any]] = None,
        note: str = "User authorization",
    ) -> Dict[str, Any]:
        """Explicitly approve an action from an external/user-controlled source.

        This method must be called by a user or external authorization service,
        not by the agent itself.
        """
        if (
            self.receipt_verifier is None
            or not isinstance(receipt, dict)
            or receipt.get("action_id") != action_id
            or not isinstance(receipt.get("approved_by"), str)
            or not receipt["approved_by"].strip()
        ):
            return {"approved": False, "reason": "A verified external approval receipt is required", "status": ApprovalStatus.DENIED.value}
        with self._lock:
            if action_id not in self._approvals:
                return {"approved": False, "reason": f"Approval request '{action_id}' not found", "status": ApprovalStatus.DENIED.value}
            request = self._approvals[action_id]
            if request["status"] != ApprovalStatus.PENDING.value:
                return {"approved": False, "reason": "Approval request is no longer pending", "status": request["status"]}
            if time.time() - request["requested_at"] > self.approval_timeout_seconds:
                request["status"] = ApprovalStatus.EXPIRED.value
                return {"approved": False, "reason": "Approval request expired", "status": ApprovalStatus.EXPIRED.value}
            if not self.receipt_verifier(receipt, copy.deepcopy(request["action_binding"])):
                return {"approved": False, "reason": "External approval receipt verification failed", "status": ApprovalStatus.DENIED.value}
            request["status"] = ApprovalStatus.APPROVED.value
            request["approved_by"] = receipt["approved_by"]
            request["approval_note"] = note
        return {
            "approved": True,
            "action_id": action_id,
            "status": ApprovalStatus.APPROVED.value,
            "approved_by": receipt["approved_by"],
            "note": note,
            "message": "Approval granted by external authorization.",
        }

    def deny_action(self, action_id: str, denied_by: str = "system", note: str = "Denied by policy or user") -> Dict[str, Any]:
        """Deny an approval request."""
        with self._lock:
            if action_id not in self._approvals:
                return {"approved": False, "reason": f"Approval request '{action_id}' not found", "status": ApprovalStatus.DENIED.value}
            request = self._approvals[action_id]
            if request["status"] != ApprovalStatus.PENDING.value:
                return {"approved": False, "reason": "Approval request is no longer pending", "status": request["status"]}
            request["status"] = ApprovalStatus.DENIED.value
            request["denied_by"] = denied_by
            request["approval_note"] = note
        return {
            "approved": False,
            "action_id": action_id,
            "status": ApprovalStatus.DENIED.value,
            "denied_by": denied_by,
            "note": note,
            "message": "Approval denied.",
        }

    def is_approved(self, action_id: str) -> bool:
        with self._lock:
            if action_id not in self._approvals:
                return False
            request = self._approvals[action_id]
            if time.time() - request["requested_at"] > self.approval_timeout_seconds:
                request["status"] = ApprovalStatus.EXPIRED.value
                return False
            return request["status"] == ApprovalStatus.APPROVED.value and not request.get("consumed", False)

    def consume_approval(self, action_id: str, action_binding: Optional[Dict[str, Any]] = None) -> bool:
        """Verify and consume an exact, unexpired approval once."""
        if not isinstance(action_binding, dict):
            return False
        with self._lock:
            if not self.is_approved(action_id):
                return False
            request = self._approvals[action_id]
            canonical_binding = json.dumps(action_binding, sort_keys=True, separators=(",", ":"), default=str)
            binding_hash = hashlib.sha256(canonical_binding.encode("utf-8")).hexdigest()
            if binding_hash != request.get("binding_hash"):
                return False
            request["consumed"] = True
            return True

    def verify_approval(self, action_id: str, action_binding: Optional[Dict[str, Any]] = None) -> bool:
        """Verify an approval and exact action binding without consuming it."""
        if not isinstance(action_binding, dict) or not self.is_approved(action_id):
            return False
        with self._lock:
            request = self._approvals[action_id]
            canonical_binding = json.dumps(action_binding, sort_keys=True, separators=(",", ":"), default=str)
            binding_hash = hashlib.sha256(canonical_binding.encode("utf-8")).hexdigest()
            return binding_hash == request.get("binding_hash")

    def check_approval_status(self, action_id: str) -> Dict[str, Any]:
        if action_id not in self._approvals:
            return {"found": False, "status": "unknown"}
        request = self._approvals[action_id]
        return {
            "found": True,
            "status": request["status"],
            "requested_at": request["requested_at"],
            "approved_by": request.get("approved_by"),
            "approval_note": request.get("approval_note"),
        }

    def get_pending_approvals(self) -> List[str]:
        return [k for k, v in self._approvals.items() if v["status"] == ApprovalStatus.PENDING.value]

    def auto_deny_expired(self) -> int:
        """Auto-deny expired approvals (not automatic approval)."""
        count = 0
        for action_id, request in self._approvals.items():
            if request["status"] == ApprovalStatus.PENDING.value:
                if time.time() - request["requested_at"] > self.approval_timeout_seconds:
                    request["status"] = ApprovalStatus.EXPIRED.value
                    request["denied_by"] = "system_expiry"
                    request["approval_note"] = "Expired before approval granted."
                    count += 1
        return count

    def is_protected(self, key: str) -> bool:
        return key in self._protected_keys
