"""API principal parsing and centralized role permissions."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from functools import lru_cache
import secrets


_TENANT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_ROLES = {"admin", "reader", "trainer", "evaluator", "knowledge_editor"}
_PERMISSIONS = {
    "admin": frozenset({
        "read", "inference", "training:read", "training:write",
        "evaluation:read", "evaluation:run", "knowledge:read",
        "knowledge:write", "knowledge:review", "knowledge:delete",
    }),
    "reader": frozenset({"read", "inference", "training:read", "evaluation:read", "knowledge:read"}),
    "trainer": frozenset({"read", "inference", "training:read", "training:write"}),
    "evaluator": frozenset({"read", "inference", "evaluation:read", "evaluation:run"}),
    "knowledge_editor": frozenset({"read", "knowledge:read", "knowledge:write", "knowledge:review"}),
}


@dataclass(frozen=True)
class Principal:
    principal_id: str
    tenant_id: str
    roles: frozenset[str]

    def permits(self, permission: str) -> bool:
        if permission == "admin:only":
            return "admin" in self.roles
        return any(permission in _PERMISSIONS[role] for role in self.roles)


@lru_cache(maxsize=8)
def _parse_principal_map(raw: str) -> dict[str, Principal]:
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("VEYRA_API_PRINCIPALS must be valid JSON") from exc
    if not isinstance(entries, dict) or not entries:
        raise ValueError("VEYRA_API_PRINCIPALS must map key fingerprints to principals")
    principals: dict[str, Principal] = {}
    for fingerprint, entry in entries.items():
        if not isinstance(fingerprint, str) or not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
            raise ValueError("Principal keys must be lowercase SHA-256 fingerprints")
        if not isinstance(entry, dict):
            raise ValueError("Each principal entry must be an object")
        if set(entry) != {"tenant_id", "roles"}:
            raise ValueError("Principal entries must contain only tenant_id and roles")
        tenant_id = entry.get("tenant_id")
        roles = entry.get("roles")
        if not isinstance(tenant_id, str) or not _TENANT_ID.fullmatch(tenant_id):
            raise ValueError("Each principal must have a valid tenant_id")
        if (
            not isinstance(roles, list)
            or not roles
            or any(not isinstance(role, str) or role not in _ROLES for role in roles)
        ):
            raise ValueError("Each principal must have one or more recognized roles")
        principal_id = "key:" + fingerprint[:16]
        principals[fingerprint] = Principal(principal_id, tenant_id, frozenset(roles))
    if len({principal.tenant_id for principal in principals.values()}) > 1:
        raise ValueError(
            "Multiple tenant identities are disabled until shared model and artifact state is scoped"
        )
    return principals


def principal_for_token(
    token: str | None,
    *,
    api_key: str | None,
    principal_config: str | None,
    default_tenant: str = "local",
) -> Principal | None:
    if not isinstance(default_tenant, str) or not _TENANT_ID.fullmatch(default_tenant):
        raise ValueError("VEYRA_TENANT_ID must be a valid tenant identifier")
    if principal_config:
        principals = _parse_principal_map(principal_config)
        if token:
            fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
            return principals.get(fingerprint)
        return None
    if api_key:
        if token is None:
            return None
        if secrets.compare_digest(token, api_key):
            return Principal("legacy-api-key", default_tenant, frozenset({"admin"}))
        return None
    if token is None:
        return Principal("local", "local", frozenset({"admin"}))
    return None


def required_permission(method: str, path: str) -> str:
    if path.startswith("/api/knowledge/"):
        if method == "GET":
            return "knowledge:read"
        if method == "POST" and path.endswith("/review"):
            return "knowledge:review"
        if method == "POST":
            return "knowledge:write"
        if method == "DELETE":
            return "knowledge:delete"
        return "admin:only"
    if path.startswith("/api/training/"):
        if method == "GET":
            return "training:read"
        if method == "POST" and path.endswith("/cancel"):
            return "training:write"
        if method == "POST":
            return "training:write"
        return "admin:only"
    if path == "/api/evaluations":
        return "evaluation:read"
    if path == "/api/evaluate":
        return "evaluation:run"
    if (
        path in {"/api/generate", "/v1/completions", "/v1/chat/completions"}
        or path.startswith("/v1/backends/") and path.endswith("/completions")
    ):
        return "inference"
    if method == "GET":
        return "read"
    return "admin:only"
