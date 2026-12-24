#!/usr/bin/env python3
"""Agent framework: approval system for high-impact actions with explicit user authorization.

Two independent external-authorization paths are supported:
  1. Verified external approval receipts (`receipt_verifier` callable).
  2. HMAC-SHA256 signed human approval tokens (`ApprovalTokenAuthority`) bound
     to the exact action binding, with principal validation, single-use
     nonces and expiry.

The agent itself can never approve its own action: requests are created
pending and only an external/user-controlled caller can approve them.
"""
from __future__ import annotations

from typing import Callable, Dict, Any, Optional, List
from enum import Enum
import time
import hashlib
import hmac
import json
import copy
import os
import secrets
import threading


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
    AUTO_DENIED = "auto_denied"


# Programmatic/agent principal names that may never approve an action.
DISALLOWED_SELF_PRINCIPALS = frozenset({
    "agent", "self", "assistant", "model", "veyra", "auto", "autonomous", "subagent", "llm",
})


class ApprovalTokenAuthority:
    """Issues and verifies HMAC-SHA256 human approval tokens bound to exact action hashes.

    Prevents a free-form username or boolean from impersonating an authenticated
    human when strict cryptographic enforcement (`require_signed_token=True`)
    is active.
    """

    def __init__(self, secret_key: Optional[bytes] = None):
        env_secret = os.getenv("VEYRA_APPROVAL_HMAC_SECRET")
        if secret_key is not None:
            self._secret = secret_key
        elif env_secret:
            self._secret = env_secret.encode("utf-8")
        else:
            # Ephemeral process-local authority secret (never exposed to model outputs)
            self._secret = secrets.token_bytes(32)

    def issue_token(
        self,
        action_id: str,
        principal: str,
        binding_hash: str,
        ttl_seconds: float = 300.0,
    ) -> Dict[str, Any]:
        if not principal or principal.strip().lower() in DISALLOWED_SELF_PRINCIPALS:
            raise ValueError(f"Principal '{principal}' is not an eligible human approver")
        issued_at = time.time()
        expires_at = issued_at + ttl_seconds
        nonce = secrets.token_hex(16)
        payload = f"{action_id}|{principal.strip()}|{binding_hash}|{issued_at:.6f}|{expires_at:.6f}|{nonce}"
        signature = hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return {
            "action_id": action_id,
            "principal": principal.strip(),
            "binding_hash": binding_hash,
            "issued_at": issued_at,
            "expires_at": expires_at,
            "nonce": nonce,
            "signature": signature,
        }

    def verify_token(
        self,
        token: Dict[str, Any],
        expected_action_id: str,
        expected_binding_hash: str,
    ) -> bool:
        if not isinstance(token, dict):
            return False
        try:
            action_id = str(token["action_id"])
            principal = str(token["principal"]).strip()
            binding_hash = str(token["binding_hash"])
            issued_at = float(token["issued_at"])
            expires_at = float(token["expires_at"])
            nonce = str(token["nonce"])
            signature = str(token["signature"])
        except (KeyError, TypeError, ValueError):
            return False

        if not principal or principal.lower() in DISALLOWED_SELF_PRINCIPALS:
            return False
        if action_id != expected_action_id or binding_hash != expected_binding_hash:
            return False
        now = time.time()
        if now > expires_at or issued_at > now + 5.0:
            return False
        payload = f"{action_id}|{principal}|{binding_hash}|{issued_at:.6f}|{expires_at:.6f}|{nonce}"
        expected_sig = hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(signature, expected_sig)


class ApprovalSystem:
    """Explicit approval mechanism for high-impact agent actions.

    The agent must NOT be able to approve its own high-impact actions.
    Approval must come from an external/user-controlled mechanism.

    Invariants kept by this implementation:
      - A request id is single-use: re-requesting an existing id is rejected.
      - An approval is bound to the exact action binding and is consumed once.
      - A consumed or no-longer-pending approval can never be approved again.
      - With `require_signed_token=True`, an approval only counts when it was
        granted with a verified HMAC token from the external authority.
    """

    def __init__(
        self,
        approval_timeout_seconds: float = 300.0,
        receipt_verifier: Optional[Callable[[Dict[str, Any], Dict[str, Any]], bool]] = None,
        require_signed_token: bool = False,
        token_authority: Optional[ApprovalTokenAuthority] = None,
    ):
        self._approvals: Dict[str, Dict[str, Any]] = {}
        self.approval_timeout_seconds = approval_timeout_seconds
        self.receipt_verifier = receipt_verifier
        self.require_signed_token = require_signed_token
        self.token_authority = token_authority or ApprovalTokenAuthority()
        self._used_nonces: set[str] = set()
        self._lock = threading.RLock()
        # Protection: approval system must be protected from agent modification
        self._protected_keys = {
            "approval_timeout_seconds",
            "approvals",
            "receipt_verifier",
            "require_signed_token",
            "token_authority",
        }

    @property
    def approvals(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._approvals)

    @staticmethod
    def compute_binding_hash(action_binding: Optional[Dict[str, Any]]) -> str:
        canonical = json.dumps(action_binding or {}, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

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
            if action_id in self._approvals:
                raise ValueError(f"Approval request '{action_id}' already exists")
        binding = copy.deepcopy(action_binding or {})
        binding_hash = self.compute_binding_hash(binding)
        request = {
            "action_id": action_id,
            "action_description": action_description,
            "permission_level": permission_level,
            "reason": reason,
            "action_binding": binding,
            "binding_hash": binding_hash,
            "consumed": False,
            "cryptographically_verified": False,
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
            "binding_hash": binding_hash,
            "status": ApprovalStatus.PENDING.value,
            "requires_approval": True,
            "auto_approved": False,
            "message": f"Approval required for action '{action_description}' at permission level '{permission_level}'.",
        }

    def issue_human_approval_token(self, action_id: str, principal: str) -> Dict[str, Any]:
        """Issue a signed HMAC token from the external authority for a pending request."""
        with self._lock:
            request = self._approvals.get(action_id)
        if request is None:
            raise KeyError(f"Unknown approval request: {action_id}")
        return self.token_authority.issue_token(
            action_id=action_id,
            principal=principal,
            binding_hash=request["binding_hash"],
            ttl_seconds=self.approval_timeout_seconds,
        )

    def approve_action(
        self,
        action_id: str,
        approved_by: Optional[Any] = None,
        note: str = "User authorization",
        auth_token: Optional[Dict[str, Any]] = None,
        receipt: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Explicitly approve an action from an external/user-controlled source.

        Dispatches on the authorization material provided:
          - a dict passed as `approved_by` (or the `receipt` keyword) selects the
            verified external receipt path (`receipt_verifier`), otherwise
          - a principal string selects the human-principal path with optional
            HMAC-signed token enforcement.

        This method must be called by a user or external authorization service,
        not by the agent itself.
        """
        # Back-compat: a dict passed as the second positional argument is a receipt.
        if isinstance(approved_by, dict) and receipt is None:
            receipt = approved_by
            approved_by = None
        if receipt is not None:
            return self._approve_via_receipt(action_id, receipt, note)
        return self._approve_via_principal(action_id, approved_by, note, auth_token)

    def _approve_via_receipt(
        self,
        action_id: str,
        receipt: Dict[str, Any],
        note: str,
    ) -> Dict[str, Any]:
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
            if request["status"] != ApprovalStatus.PENDING.value or request.get("consumed", False):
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

    def _approve_via_principal(
        self,
        action_id: str,
        approved_by: Any,
        note: str,
        auth_token: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        with self._lock:
            if action_id not in self._approvals:
                return {
                    "approved": False,
                    "reason": f"Approval request '{action_id}' not found",
                    "status": ApprovalStatus.DENIED.value,
                }
            if not isinstance(approved_by, str) or not approved_by.strip():
                return {
                    "approved": False,
                    "reason": "Approver principal is required",
                    "status": ApprovalStatus.DENIED.value,
                }
            principal = approved_by.strip()
            if principal.lower() in DISALLOWED_SELF_PRINCIPALS:
                return {
                    "approved": False,
                    "reason": f"Agent/model principal '{principal}' is prohibited from approving actions",
                    "status": ApprovalStatus.DENIED.value,
                }

            request = self._approvals[action_id]
            if request["status"] != ApprovalStatus.PENDING.value or request.get("consumed", False):
                return {
                    "approved": False,
                    "reason": "Approval request is no longer pending",
                    "status": request["status"],
                }
            if time.time() - request["requested_at"] > self.approval_timeout_seconds:
                request["status"] = ApprovalStatus.EXPIRED.value
                return {
                    "approved": False,
                    "reason": "Approval request expired",
                    "status": ApprovalStatus.EXPIRED.value,
                }

            crypto_verified = False
            if auth_token is not None:
                if not isinstance(auth_token, dict):
                    return {
                        "approved": False,
                        "reason": "Malformed approval token",
                        "status": ApprovalStatus.DENIED.value,
                    }
                nonce = str(auth_token.get("nonce", ""))
                if not nonce or nonce in self._used_nonces:
                    return {
                        "approved": False,
                        "reason": "Replay or invalid approval token nonce",
                        "status": ApprovalStatus.DENIED.value,
                    }
                if not self.token_authority.verify_token(auth_token, action_id, request["binding_hash"]):
                    return {
                        "approved": False,
                        "reason": "Cryptographic HMAC approval token verification failed",
                        "status": ApprovalStatus.DENIED.value,
                    }
                if str(auth_token.get("principal", "")).strip() != principal:
                    return {
                        "approved": False,
                        "reason": "Token principal mismatch",
                        "status": ApprovalStatus.DENIED.value,
                    }
                self._used_nonces.add(nonce)
                crypto_verified = True
            elif self.require_signed_token:
                return {
                    "approved": False,
                    "reason": "Signed cryptographic human approval token is required by policy",
                    "status": ApprovalStatus.DENIED.value,
                }

            request["status"] = ApprovalStatus.APPROVED.value
            request["approved_by"] = principal
            request["approval_note"] = note
            request["cryptographically_verified"] = crypto_verified
        return {
            "approved": True,
            "action_id": action_id,
            "status": ApprovalStatus.APPROVED.value,
            "approved_by": principal,
            "cryptographically_verified": crypto_verified,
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
            if self.require_signed_token and not request.get("cryptographically_verified", False):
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
            binding_hash = self.compute_binding_hash(action_binding)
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
            return self.compute_binding_hash(action_binding) == request.get("binding_hash")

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
            "cryptographically_verified": request.get("cryptographically_verified", False),
            "consumed": request.get("consumed", False),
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
