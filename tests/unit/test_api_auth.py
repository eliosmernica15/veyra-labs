import hashlib
import json

import pytest

from services.api.auth import principal_for_token, required_permission


def _config(token, tenant_id, roles):
    fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return json.dumps({fingerprint: {"tenant_id": tenant_id, "roles": roles}})


def test_hashed_api_principal_resolves_tenant_and_role_permissions():
    token = "tenant-reader-secret"
    principal = principal_for_token(
        token,
        api_key=None,
        principal_config=_config(token, "tenant-alpha", ["reader"]),
    )

    assert principal is not None
    assert principal.tenant_id == "tenant-alpha"
    assert principal.permits(required_permission("GET", "/api/models"))
    assert principal.permits(required_permission("POST", "/api/generate"))
    assert not principal.permits(required_permission("POST", "/api/training/runs"))
    assert principal_for_token(
        "other-secret",
        api_key=None,
        principal_config=_config(token, "tenant-alpha", ["reader"]),
    ) is None


def test_principal_configuration_rejects_unknown_role_and_invalid_tenant():
    token = "key"
    fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
    invalid_role = json.dumps({
        fingerprint: {"tenant_id": "tenant", "roles": ["owner"]}
    })
    invalid_tenant = json.dumps({
        fingerprint: {"tenant_id": "../other", "roles": ["reader"]}
    })

    with pytest.raises(ValueError, match="recognized roles"):
        principal_for_token(token, api_key=None, principal_config=invalid_role)
    with pytest.raises(ValueError, match="valid tenant_id"):
        principal_for_token(token, api_key=None, principal_config=invalid_tenant)


def test_permission_policy_defaults_unknown_mutations_to_admin():
    assert required_permission("PUT", "/api/unknown") == "admin:only"
    assert required_permission("POST", "/api/evaluate") == "evaluation:run"
    assert required_permission("POST", "/api/knowledge/documents/item/review") == "knowledge:review"


def test_principal_configuration_rejects_multiple_tenants_until_storage_is_scoped():
    first, second = "tenant-one-key", "tenant-two-key"
    config = json.dumps({
        hashlib.sha256(first.encode()).hexdigest(): {
            "tenant_id": "tenant-one",
            "roles": ["reader"],
        },
        hashlib.sha256(second.encode()).hexdigest(): {
            "tenant_id": "tenant-two",
            "roles": ["reader"],
        },
    })

    with pytest.raises(ValueError, match="Multiple tenant identities are disabled"):
        principal_for_token(first, api_key=None, principal_config=config)
