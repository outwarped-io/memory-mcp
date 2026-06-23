"""Unit tests for the Phase 2a per-env ACL enforcement in :mod:`memory_mcp.rbac`.

These cover the enforcement gate that :func:`rbac.require` becomes when
``AUTH_MODE`` is ``oidc`` / ``entra`` (ADR 0001 §3), and — critically — the
``AUTH_MODE=none`` pass-through that keeps local-dev / CI behaviour unchanged.

The enforcement logic is pure / in-memory: it consults ``ctx.env_roles``
(pre-loaded in ``_resolve_ctx`` from the ``env_acls`` table) and the process
``Settings.auth_mode``. No DB is touched here — the DB round-trips
(bootstrap, grant/revoke/browse, env_roles preload) live in
``tests/integration/test_env_acl.py``.

Enforcement contract under test (the flat hierarchy from ADR 0001 §3):

* granted ``reader`` satisfies ``{read}``
* granted ``writer`` satisfies ``{read, write}``
* granted ``admin``  satisfies ``{read, write, admin, delete}``
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Literal

import pytest

from memory_mcp import config, rbac
from memory_mcp.errors import ForbiddenEnvError, UnauthorizedError
from memory_mcp.identity import AgentContext


def _set_auth_mode(monkeypatch: pytest.MonkeyPatch, mode: Literal["none", "oidc", "entra"]) -> None:
    """Force ``rbac.require``'s ``get_settings()`` to report ``mode``.

    ``rbac.require`` imports ``get_settings`` from :mod:`memory_mcp.config`
    inside the function body, so patching the module attribute is sufficient
    and avoids tripping the ``Settings`` issuer/audience validators that a
    real ``auth_mode='oidc'`` construction would require.
    """
    monkeypatch.setattr(config, "get_settings", lambda: SimpleNamespace(auth_mode=mode))


def _ctx(*, principal_id: str | None = None, env_roles: dict[uuid.UUID, str] | None = None) -> AgentContext:
    return AgentContext(
        agent_id=uuid.uuid4(),
        agent_name="test",
        principal_id=principal_id,
        env_roles=env_roles or {},
    )


# ---------------------------------------------------------------------------
# AUTH_MODE=none — the load-bearing backward-compat invariant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("action", ["read", "write", "admin", "delete"])
def test_auth_off_is_passthrough_even_with_no_principal_and_no_grant(
    monkeypatch: pytest.MonkeyPatch,
    action: rbac.Role,
) -> None:
    """``AUTH_MODE=none`` must never deny — local-dev / CI keep working.

    Asserts both halves: the call returns ``None`` (allowed) AND it does not
    raise either auth error, even though the ctx carries no principal and no
    grant on the target env (the exact shape an unauthenticated local request
    has).
    """
    _set_auth_mode(monkeypatch, "none")
    env_id = uuid.uuid4()
    ctx = _ctx(principal_id=None, env_roles={})

    try:
        result = rbac.require(action, env_id, ctx)
    except (UnauthorizedError, ForbiddenEnvError) as exc:  # pragma: no cover - failure path
        pytest.fail(f"AUTH_MODE=none must be a pass-through but raised {exc!r} for action {action!r}")

    assert result is None, "require() must return None (callers rely on the side-effect contract, not a value)"


def test_auth_off_passthrough_for_global_op(monkeypatch: pytest.MonkeyPatch) -> None:
    """Global ops (``env_id=None``) are allowed under ``AUTH_MODE=none`` too."""
    _set_auth_mode(monkeypatch, "none")
    assert rbac.require("admin", None, _ctx()) is None


# ---------------------------------------------------------------------------
# AUTH_MODE!=none — unauthenticated principal is rejected
# ---------------------------------------------------------------------------


def test_auth_on_no_principal_raises_unauthorized_for_env_op(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_auth_mode(monkeypatch, "oidc")
    env_id = uuid.uuid4()
    with pytest.raises(UnauthorizedError) as exc_info:
        rbac.require("read", env_id, _ctx(principal_id=None))
    assert exc_info.value.code == "UNAUTHORIZED"


def test_auth_on_no_principal_raises_unauthorized_for_global_op(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even global ops require *an authenticated principal* when auth is on."""
    _set_auth_mode(monkeypatch, "entra")
    with pytest.raises(UnauthorizedError):
        rbac.require("admin", None, _ctx(principal_id=None))


# ---------------------------------------------------------------------------
# AUTH_MODE!=none — global ops require only a principal, not an env grant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("action", ["read", "write", "admin", "delete"])
def test_auth_on_global_op_allows_any_authenticated_principal(
    monkeypatch: pytest.MonkeyPatch,
    action: rbac.Role,
) -> None:
    """``env_create`` / ``env_list`` (``env_id=None``) need only a principal.

    This is what lets the bootstrap rule work: the first ``env_create_`` call
    is authorised by authentication alone, then seeds the admin grant.
    """
    _set_auth_mode(monkeypatch, "oidc")
    # No env_roles at all — global op must still pass on principal alone.
    assert rbac.require(action, None, _ctx(principal_id="user-alice", env_roles={})) is None


# ---------------------------------------------------------------------------
# AUTH_MODE!=none — env-scoped grant matrix
# ---------------------------------------------------------------------------


def test_auth_on_missing_grant_raises_forbidden(monkeypatch: pytest.MonkeyPatch) -> None:
    """Authenticated principal with no grant on the env is denied — and the
    error carries the env + required action, not a silent allow."""
    _set_auth_mode(monkeypatch, "oidc")
    target = uuid.uuid4()
    other = uuid.uuid4()
    ctx = _ctx(principal_id="user-bob", env_roles={other: "admin"})

    with pytest.raises(ForbiddenEnvError) as exc_info:
        rbac.require("read", target, ctx)

    assert exc_info.value.code == "FORBIDDEN_ENV"
    assert exc_info.value.details["env_id"] == str(target)
    assert exc_info.value.details["required"] == "read"
    # Negative: a *missing* grant must not leak a 'granted' field.
    assert "granted" not in exc_info.value.details


# (granted_role, allowed_actions) — the flat hierarchy from ADR 0001 §3.
_HIERARCHY: list[tuple[str, set[str]]] = [
    ("reader", {"read"}),
    ("writer", {"read", "write"}),
    ("admin", {"read", "write", "admin", "delete"}),
]


@pytest.mark.parametrize(("granted", "allowed"), _HIERARCHY)
def test_auth_on_role_hierarchy_allows_and_denies(
    monkeypatch: pytest.MonkeyPatch,
    granted: str,
    allowed: set[str],
) -> None:
    """For each granted role, every satisfied action is allowed AND every
    unsatisfied action is denied — positive + negative in one test."""
    _set_auth_mode(monkeypatch, "oidc")
    env_id = uuid.uuid4()
    ctx = _ctx(principal_id="user-carol", env_roles={env_id: granted})

    all_actions: list[rbac.Role] = ["read", "write", "admin", "delete"]
    for action in all_actions:
        if action in allowed:
            assert rbac.require(action, env_id, ctx) is None, f"granted={granted!r} must satisfy action={action!r}"
        else:
            with pytest.raises(ForbiddenEnvError) as exc_info:
                rbac.require(action, env_id, ctx)
            assert exc_info.value.details["granted"] == granted
            assert exc_info.value.details["required"] == action


def test_auth_on_unknown_granted_role_denies(monkeypatch: pytest.MonkeyPatch) -> None:
    """A grant row carrying a role outside the known set satisfies nothing
    (fail-closed), rather than being silently treated as admin."""
    _set_auth_mode(monkeypatch, "oidc")
    env_id = uuid.uuid4()
    ctx = _ctx(principal_id="user-dave", env_roles={env_id: "superuser"})
    with pytest.raises(ForbiddenEnvError):
        rbac.require("read", env_id, ctx)
