"""Inbound OIDC bearer-token validation for the /mcp sub-app (Phase 2a).

This module implements the three ``AUTH_MODE`` shapes documented in
``docs/adr/0001-auth-phase-2a.md`` §1:

* ``none``  — passthrough; no JWT required (LOCAL-ONLY; dev + CI default).
* ``oidc``  — generic OIDC bearer-token validation against any IdP's JWKS.
* ``entra`` — convenience preset that derives issuer/audience from an Entra
  tenant + app id; otherwise identical to ``oidc``.

Design notes
------------

* **Asymmetric algorithms only.** ``_ALLOWED_ALGORITHMS`` excludes HS*/none so
  alg-confusion attacks (a token signed with the JWKS modulus as an HMAC
  secret) are rejected outright. Entra issues RS256.
* **JWKS cache** holds a single ``asyncio.Lock`` across the network fetch.
  That serialises concurrent refreshes; acceptable because auth is OFF by
  default and the volume on the refresh path is low. The cache implements
  TTL-hit / conditional-GET (ETag / ``If-None-Match``) / stale-while-revalidate
  so a JWKS outage does not immediately break every caller.
* **Middleware, not a dependency.** ``AuthMiddleware`` sits *outside* the MCP
  tool-dispatch error envelope, so it cannot ``raise`` into the JSON-RPC error
  shape — it must *return* an ASGI ``Response``. ``_unauthorized_response``
  constructs the 401 body by hand for that reason.
* **Principal flows via a contextvar.** ``principal_var`` is set around
  ``call_next`` so downstream request-scoped code (``mcp_app._resolve_ctx``)
  can read the validated principal without threading it through call args.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import httpx
import jwt
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from memory_mcp.errors import UnauthorizedError

if TYPE_CHECKING:
    from memory_mcp.config import Settings

log = logging.getLogger(__name__)

# Validated principal for the current request. Set by AuthMiddleware around
# call_next; read by mcp_app._resolve_ctx. None when AUTH_MODE=none or before
# the middleware runs.
principal_var: ContextVar[str | None] = ContextVar("principal", default=None)


def current_principal() -> str | None:
    """Return the validated principal id for the in-flight request, if any."""
    return principal_var.get()


# Asymmetric signature algorithms only. Excludes HS256/384/512 (symmetric —
# alg-confusion risk against a public JWKS key) and "none".
_ALLOWED_ALGORITHMS = ("RS256", "RS384", "RS512", "ES256", "ES384", "ES512")


class _CacheEntry:
    """A single cached JWKS document plus freshness metadata."""

    __slots__ = ("jwks", "fetched_at", "etag")

    def __init__(self, jwks: dict[str, Any], fetched_at: float, etag: str | None) -> None:
        self.jwks = jwks
        self.fetched_at = fetched_at
        self.etag = etag


class JWKSCache:
    """Async JWKS fetcher with TTL + ETag conditional GET + stale-while-revalidate.

    A single entry is held per cache instance (one JWKS URL per deployment).
    Concurrent ``get_jwks`` calls serialise on an ``asyncio.Lock`` so at most
    one network fetch is in flight at a time.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float,
        stale_ttl_seconds: float,
        http_client: httpx.AsyncClient | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        import asyncio

        self._ttl = ttl_seconds
        self._stale_ttl = stale_ttl_seconds
        self._clock = clock
        self._entry: _CacheEntry | None = None
        self._client = http_client
        self._owns_client = http_client is None
        self._lock = asyncio.Lock()

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=10.0)
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def get_jwks(self, url: str) -> dict[str, Any]:
        """Return the JWKS document for ``url``, refreshing per the cache policy.

        * Fresh entry (within TTL) → served without a network call.
        * Stale entry → conditional GET with ``If-None-Match``; 304 refreshes
          the freshness stamp, 200 replaces the document.
        * Fetch failure with a still-within-stale-window entry → served stale
          with a WARN.
        * Fetch failure with no usable entry → ``UnauthorizedError``.
        """
        async with self._lock:
            now = self._clock()
            entry = self._entry

            if entry is not None and (now - entry.fetched_at) < self._ttl:
                return entry.jwks

            headers: dict[str, str] = {}
            if entry is not None and entry.etag is not None:
                headers["If-None-Match"] = entry.etag

            try:
                response = await self._get_client().get(url, headers=headers)
            except httpx.HTTPError as exc:
                if entry is not None and (now - entry.fetched_at) < (self._ttl + self._stale_ttl):
                    log.warning("jwks: fetch failed (%s); serving stale keys within stale TTL", exc)
                    return entry.jwks
                raise UnauthorizedError("JWKS endpoint unreachable and no usable cached keys") from exc

            if response.status_code == 304 and entry is not None:
                entry.fetched_at = now
                return entry.jwks

            if response.status_code != 200:
                if entry is not None and (now - entry.fetched_at) < (self._ttl + self._stale_ttl):
                    log.warning("jwks: unexpected status %s; serving stale keys", response.status_code)
                    return entry.jwks
                raise UnauthorizedError(f"JWKS endpoint returned status {response.status_code}")

            jwks = response.json()
            self._entry = _CacheEntry(
                jwks=jwks,
                fetched_at=now,
                etag=response.headers.get("ETag"),
            )
            return jwks


async def validate_bearer_token(
    token: str,
    *,
    settings: Settings,
    jwks_cache: JWKSCache,
) -> str:
    """Validate ``token`` against the configured IdP and return the principal id.

    Raises :class:`UnauthorizedError` on any validation failure (unknown key,
    bad signature, wrong issuer/audience, expired, missing principal claim).
    """
    jwks_url = settings.resolved_jwks_url
    if jwks_url is None:
        raise UnauthorizedError("auth is enabled but no JWKS URL is resolvable")

    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise UnauthorizedError("malformed bearer token") from exc

    kid = header.get("kid")
    jwks = await jwks_cache.get_jwks(jwks_url)

    try:
        jwk_set = jwt.PyJWKSet.from_dict(jwks)
    except (jwt.PyJWTError, KeyError, TypeError) as exc:
        raise UnauthorizedError("malformed JWKS document") from exc

    signing_key = None
    for key in jwk_set.keys:
        if kid is None or key.key_id == kid:
            signing_key = key
            break
    if signing_key is None:
        raise UnauthorizedError("no JWKS key matches the token kid")

    try:
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=list(_ALLOWED_ALGORITHMS),
            audience=settings.oidc_audience,
            issuer=settings.oidc_issuer,
            options={"require": ["exp", "iss", "aud"]},
        )
    except jwt.PyJWTError as exc:
        raise UnauthorizedError("bearer token validation failed") from exc

    return _extract_principal(claims, settings.auth_mode)


def _extract_principal(claims: dict[str, Any], auth_mode: str) -> str:
    """Pull the stable principal id from validated token claims.

    Entra exposes the immutable object id as ``oid``; generic OIDC uses
    ``sub``. Falls back to ``sub`` for Entra tokens that omit ``oid``.
    """
    principal = (claims.get("oid") or claims.get("sub")) if auth_mode == "entra" else claims.get("sub")
    if not principal:
        raise UnauthorizedError("token carries no principal claim (oid/sub)")
    return str(principal)


def _extract_bearer(header_value: str | None) -> str | None:
    """Return the token from an ``Authorization: Bearer <token>`` header."""
    if not header_value:
        return None
    parts = header_value.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def _unauthorized_response(detail: str) -> Response:
    """Build a 401 ASGI response with the canonical error envelope."""
    body = json.dumps({"error": {"code": "UNAUTHORIZED", "message": detail}})
    return Response(
        content=body,
        status_code=401,
        media_type="application/json",
        headers={"WWW-Authenticate": "Bearer"},
    )


class AuthMiddleware(BaseHTTPMiddleware):
    """Validate inbound bearer tokens on the /mcp sub-app.

    Passthrough when ``settings.auth_mode == 'none'``. Otherwise every request
    must carry a valid ``Authorization: Bearer <jwt>`` header; the validated
    principal id is exposed to downstream code via :data:`principal_var`.
    """

    def __init__(
        self,
        app: Any,
        *,
        settings: Settings,
        jwks_cache: JWKSCache | None = None,
    ) -> None:
        super().__init__(app)
        self._settings = settings
        if settings.auth_mode != "none":
            self._jwks_cache = jwks_cache or JWKSCache(
                ttl_seconds=settings.oidc_jwks_cache_ttl_seconds,
                stale_ttl_seconds=settings.oidc_jwks_stale_ttl_seconds,
            )
        else:
            self._jwks_cache = jwks_cache

    async def dispatch(  # type: ignore[override]
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if self._settings.auth_mode == "none":
            return await call_next(request)

        token = _extract_bearer(request.headers.get("Authorization"))
        if token is None:
            return _unauthorized_response("missing or malformed Authorization header")

        assert self._jwks_cache is not None  # set whenever auth_mode != none
        try:
            principal = await validate_bearer_token(
                token,
                settings=self._settings,
                jwks_cache=self._jwks_cache,
            )
        except UnauthorizedError as exc:
            return _unauthorized_response(str(exc))

        token_reset = principal_var.set(principal)
        try:
            return await call_next(request)
        finally:
            principal_var.reset(token_reset)


__all__ = [
    "AuthMiddleware",
    "JWKSCache",
    "current_principal",
    "principal_var",
    "validate_bearer_token",
]
