"""Inbound authentication for memory-mcp.

Phase 2a: optional OIDC bearer-token validation gated by ``AUTH_MODE``
(``none`` / ``oidc`` / ``entra``). The public surface re-exported here is the
stable import target; ``memory_mcp.auth.oidc`` is the implementation module.
"""

from memory_mcp.auth.oidc import (
    AuthMiddleware,
    JWKSCache,
    current_principal,
    principal_var,
    validate_bearer_token,
)

__all__ = [
    "AuthMiddleware",
    "JWKSCache",
    "current_principal",
    "principal_var",
    "validate_bearer_token",
]
