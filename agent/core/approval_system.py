#!/usr/bin/env python3
"""Agent framework: approval system for high-impact actions with explicit user authorization."""
from __future__ import annotations

from typing import Dict, Any, Optional, List
from enum import Enum
import time
import hashlib
from functools import wraps
import json
import threading


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
    AUTO_DENIED = "auto_denied"


def _locked(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


class ApprovalSystem:
    """Explicit approval mechanism for high-impact agent actions.

    The agent must NOT be able to approve its own high-impact actions.
    Approval must come from an external/user-controlled mechanism.
    """

    def __init__(self, approval_timeout_seconds: float = 300.0):
        self.approvals: Dict[str, Dict[str, Any]] = {}
        self.approval_timeout_seconds = approval_timeout_seconds
        self._lock = threading.RLock()
        # Protection: approval system must be protected from agent modification
        self._protected_keys = {"approval_timeout_seconds", "approvals"}

    @_locked
    def request_approval(
        self,
        action_id: str,
        action_description: str,
        permission_level: str,
        reason: str = "",
        action_binding: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create an approval request. Does NOT auto-approve."""
        if not action_id or action_id in self.approvals:
            raise ValueError("approval ID must be nonempty and unique")
        canonical_binding = json.dumps(action_binding or {}, sort_keys=True, separators=(",", ":"), default=str)
        binding_hash = hashlib.sha256(canonical_binding.encode("utf-8")).hexdigest()
        request = {
            "action_id": action_id,
            "action_description": action_description,
            "permission_level": permission_level,
            "reason": reason,
            "action_binding": action_binding or {},
            "binding_hash": binding_hash,
            "consumed": False,
            "status": ApprovalStatus.PENDING.value,
            "requested_at": time.time(),
            "approved_by": None,
            "denied_by": None,
            "approval_note": None,
        }
        self.approvals[action_id] = request
        return {
            "approval_id": action_id,
            "status": ApprovalStatus.PENDING.value,
            "requires_approval": True,
            "auto_approved": False,
            "message": f"Approval required for action '{action_description}' at permission level '{permission_level}'.",
        }

    @_locked
    def approve_action(self, action_id: str, approved_by: str, note: str = "User authorization") -> Dict[str, Any]:
        """Explicitly approve an action from an external/user-controlled source.

        This method must be called by a user or external authorization service,
        not by the agent itself.
        """
        if action_id not in self.approvals:
            return {"approved": False, "reason": f"Approval request '{action_id}' not found", "status": ApprovalStatus.DENIED.value}
        request = self.approvals[action_id]
        # Check expiration
        if time.time() - request["requested_at"] > self.approval_timeout_seconds:
            request["status"] = ApprovalStatus.EXPIRED.value
            return {"approved": False, "reason": "Approval request expired", "status": ApprovalStatus.EXPIRED.value}
        if not isinstance(approved_by, str) or not approved_by.strip():
            return {"approved": False, "reason": "A human approver identifier is required", "status": request["status"]}
        if request["status"] != ApprovalStatus.PENDING.value or request.get("consumed"):
            return {"approved": False, "reason": "Only a pending request can be approved", "status": request["status"]}
        request["status"] = ApprovalStatus.APPROVED.value
        request["approved_by"] = approved_by
        request["approval_note"] = note
        return {
            "approved": True,
            "action_id": action_id,
            "status": ApprovalStatus.APPROVED.value,
            "approved_by": approved_by,
            "note": note,
            "message": "Approval granted by external authorization.",
        }

    @_locked
    def deny_action(self, action_id: str, denied_by: str = "system", note: str = "Denied by policy or user") -> Dict[str, Any]:
        """Deny an approval request."""
        if action_id not in self.approvals:
            return {"approved": False, "reason": f"Approval request '{action_id}' not found", "status": ApprovalStatus.DENIED.value}
        request = self.approvals[action_id]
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

    @_locked
    def is_approved(self, action_id: str) -> bool:
        if action_id not in self.approvals:
            return False
        request = self.approvals[action_id]
        # If expired, deny
        if time.time() - request["requested_at"] > self.approval_timeout_seconds:
            request["status"] = ApprovalStatus.EXPIRED.value
            return False
        return request["status"] == ApprovalStatus.APPROVED.value and not request.get("consumed", False)

    def consume_approval(self, action_id: str, action_binding: Optional[Dict[str, Any]] = None) -> bool:
        """Verify and atomically consume an exact, unexpired approval once.

        Omitting the binding is valid only for legacy requests actually bound
        to an empty object. It never bypasses a nonempty binding.
        """
        with self._lock:
            if not self.verify_approval(action_id, action_binding):
                return False
            self.approvals[action_id]["consumed"] = True
            return True

    def verify_approval(self, action_id: str, action_binding: Optional[Dict[str, Any]] = None) -> bool:
        """Verify an approval and exact action binding without consuming it."""
        with self._lock:
            if not self.is_approved(action_id):
                return False
            request = self.approvals[action_id]
            canonical = json.dumps(action_binding or {}, sort_keys=True, separators=(",", ":"), default=str)
            binding_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            return binding_hash == request.get("binding_hash")

    @_locked
    def check_approval_status(self, action_id: str) -> Dict[str, Any]:
        if action_id not in self.approvals:
            return {"found": False, "status": "unknown"}
        request = self.approvals[action_id]
        return {
            "found": True,
            "status": request["status"],
            "requested_at": request["requested_at"],
            "approved_by": request.get("approved_by"),
            "approval_note": request.get("approval_note"),
        }

    @_locked
    def get_pending_approvals(self) -> List[str]:
        return [k for k, v in self.approvals.items() if v["status"] == ApprovalStatus.PENDING.value]

    @_locked
    def auto_deny_expired(self) -> int:
        """Auto-deny expired approvals (not automatic approval)."""
        count = 0
        for action_id, request in self.approvals.items():
            if request["status"] == ApprovalStatus.PENDING.value:
                if time.time() - request["requested_at"] > self.approval_timeout_seconds:
                    request["status"] = ApprovalStatus.EXPIRED.value
                    request["denied_by"] = "system_expiry"
                    request["approval_note"] = "Expired before approval granted."
                    count += 1
        return count

    def is_protected(self, key: str) -> bool:
        return key in self._protected_keys
