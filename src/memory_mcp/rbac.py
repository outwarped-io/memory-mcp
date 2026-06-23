"""RBAC helper — single enforcement point for per-env ACLs (Phase 2a).

Forward-compat invariant: every tool calls ``rbac.require(role, env_id, ctx)``
on entry. When ``AUTH_MODE == "none"`` (local-only build, CI, dev) this is a
pass-through, preserving the v1 semantics. When ``AUTH_MODE`` is ``oidc`` or
``entra``, this becomes the enforcement gate: it consults the caller's
pre-loaded per-env roles (``ctx.env_roles``, populated in ``_resolve_ctx`` from
the ``env_acls`` table) and raises on denial.

The signature is stable:

* ``role``    — minimum action required (``read`` < ``write`` < ``admin`` /
                 ``delete``); see the flat hierarchy below
* ``env_id``  — environment being accessed; ``None`` for global / pre-env
                 operations such as ``env_create`` or ``env_list`` (these
                 require only an authenticated principal)
* ``ctx``     — request-scoped :class:`AgentContext`

Denial contract: raise :class:`memory_mcp.errors.UnauthorizedError` (no
principal) or :class:`memory_mcp.errors.ForbiddenEnvError` (no / insufficient
grant on the env). Callers call ``rbac.require(...)`` for the side effect, not
for the (``None``) return value.

**Role hierarchy (flat, per ADR 0001 §3).** The *granted* role recorded in
``env_acls.role`` is one of ``reader`` / ``writer`` / ``admin``; it satisfies a
set of *required* actions:

* ``reader`` → ``{read}``
* ``writer`` → ``{read, write}``
* ``admin``  → ``{read, write, admin, delete}``

``AUTH_MODE == "none"`` bypasses all checks entirely, matching the current
local-only semantics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal
from uuid import UUID

if TYPE_CHECKING:
    from memory_mcp.identity import AgentContext

Role = Literal["read", "write", "admin", "delete"]

# Granted env_acls role → set of required actions it satisfies (flat hierarchy).
_GRANTED_ROLE_ACTIONS: dict[str, frozenset[str]] = {
    "reader": frozenset({"read"}),
    "writer": frozenset({"read", "write"}),
    "admin": frozenset({"read", "write", "admin", "delete"}),
}


def require(
    role: Role,
    env_id: UUID | None,
    ctx: AgentContext,
) -> None:
    """Enforce that ``ctx`` may perform ``role`` against ``env_id``.

    Bypasses entirely when ``AUTH_MODE == "none"``. Otherwise:

    * raises :class:`UnauthorizedError` if no authenticated principal;
    * for ``env_id is None`` (global ops) requires only a principal;
    * otherwise looks up the caller's granted role for ``env_id`` in
      ``ctx.env_roles`` and raises :class:`ForbiddenEnvError` if the grant is
      missing or does not satisfy the required action.

    Returns ``None`` on success — callers must NOT inspect the return value.
    """
    # Imported inside the function to avoid import cycles (config/errors both
    # transitively import modules that import rbac).
    from memory_mcp.config import get_settings
    from memory_mcp.errors import ForbiddenEnvError, UnauthorizedError

    if get_settings().auth_mode == "none":
        return None

    if ctx.principal_id is None:
        raise UnauthorizedError("missing authenticated principal")

    # Global / pre-env operations require only an authenticated principal.
    if env_id is None:
        return None

    granted = ctx.env_roles.get(env_id)
    if granted is None:
        raise ForbiddenEnvError(
            "no grant on env",
            env_id=str(env_id),
            required=role,
        )

    satisfied = _GRANTED_ROLE_ACTIONS.get(granted, frozenset())
    if role not in satisfied:
        raise ForbiddenEnvError(
            "insufficient role",
            env_id=str(env_id),
            required=role,
            granted=granted,
        )

    return None


__all__ = ["Role", "require"]
