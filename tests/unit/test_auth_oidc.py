"""Unit tests for inbound OIDC JWT validation (``memory_mcp.auth.oidc``).

Covers bearer-token validation against a JWKS, principal extraction,
Authorization-header parsing, and the JWKS cache (TTL / ETag-304 /
stale-while-revalidate / hard-fail) behaviour. Uses a locally generated
RSA keypair + a matching JWKS document so no live IdP is required.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from memory_mcp.auth import oidc
from memory_mcp.config import Settings
from memory_mcp.errors import UnauthorizedError

ISSUER = "https://issuer.example/"
AUDIENCE = "api://memory-mcp"
KID = "test-key-1"


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def rsa_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="module")
def jwks(rsa_key: rsa.RSAPrivateKey) -> dict:
    return _build_jwks(rsa_key, KID)


def _build_jwks(key: rsa.RSAPrivateKey, kid: str) -> dict:
    jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
    jwk["kid"] = kid
    jwk["use"] = "sig"
    jwk["alg"] = "RS256"
    return {"keys": [jwk]}


def _mint(
    key: rsa.RSAPrivateKey,
    *,
    kid: str = KID,
    issuer: str = ISSUER,
    audience: str = AUDIENCE,
    algorithm: str = "RS256",
    drop: tuple[str, ...] = (),
    **overrides: object,
) -> str:
    now = int(time.time())
    payload: dict[str, object] = {
        "iss": issuer,
        "aud": audience,
        "sub": "user-123",
        "iat": now,
        "exp": now + 3600,
    }
    payload.update(overrides)
    for claim in drop:
        payload.pop(claim, None)
    return jwt.encode(payload, key, algorithm=algorithm, headers={"kid": kid})


def _oidc_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "_env_file": None,
        "auth_mode": "oidc",
        "oidc_issuer": ISSUER,
        "oidc_audience": AUDIENCE,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


class _StubCache:
    """Duck-typed JWKSCache that returns a fixed JWKS document."""

    def __init__(self, jwks: dict) -> None:
        self._jwks = jwks

    async def get_jwks(self, url: str) -> dict:  # noqa: ARG002
        return self._jwks


# --------------------------------------------------------------------------- #
# validate_bearer_token
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_validate_happy_path_returns_principal(rsa_key, jwks):
    token = _mint(rsa_key)
    principal = await oidc.validate_bearer_token(token, settings=_oidc_settings(), jwks_cache=_StubCache(jwks))
    assert principal == "user-123"


@pytest.mark.asyncio
async def test_validate_wrong_issuer_rejected(rsa_key, jwks):
    token = _mint(rsa_key, issuer="https://evil.example/")
    with pytest.raises(UnauthorizedError):
        await oidc.validate_bearer_token(token, settings=_oidc_settings(), jwks_cache=_StubCache(jwks))


@pytest.mark.asyncio
async def test_validate_wrong_audience_rejected(rsa_key, jwks):
    token = _mint(rsa_key, audience="api://someone-else")
    with pytest.raises(UnauthorizedError):
        await oidc.validate_bearer_token(token, settings=_oidc_settings(), jwks_cache=_StubCache(jwks))


@pytest.mark.asyncio
async def test_validate_expired_rejected(rsa_key, jwks):
    now = int(time.time())
    token = _mint(rsa_key, iat=now - 7200, exp=now - 3600)
    with pytest.raises(UnauthorizedError):
        await oidc.validate_bearer_token(token, settings=_oidc_settings(), jwks_cache=_StubCache(jwks))


@pytest.mark.asyncio
async def test_validate_missing_exp_rejected(rsa_key, jwks):
    token = _mint(rsa_key, drop=("exp",))
    with pytest.raises(UnauthorizedError):
        await oidc.validate_bearer_token(token, settings=_oidc_settings(), jwks_cache=_StubCache(jwks))


@pytest.mark.asyncio
async def test_validate_missing_aud_rejected(rsa_key, jwks):
    token = _mint(rsa_key, drop=("aud",))
    with pytest.raises(UnauthorizedError):
        await oidc.validate_bearer_token(token, settings=_oidc_settings(), jwks_cache=_StubCache(jwks))


@pytest.mark.asyncio
async def test_validate_missing_iss_rejected(rsa_key, jwks):
    token = _mint(rsa_key, drop=("iss",))
    with pytest.raises(UnauthorizedError):
        await oidc.validate_bearer_token(token, settings=_oidc_settings(), jwks_cache=_StubCache(jwks))


@pytest.mark.asyncio
async def test_validate_malformed_token_rejected(jwks):
    with pytest.raises(UnauthorizedError):
        await oidc.validate_bearer_token("not-a-jwt", settings=_oidc_settings(), jwks_cache=_StubCache(jwks))


@pytest.mark.asyncio
async def test_validate_unknown_kid_rejected(rsa_key, jwks):
    token = _mint(rsa_key, kid="some-other-kid")
    with pytest.raises(UnauthorizedError):
        await oidc.validate_bearer_token(token, settings=_oidc_settings(), jwks_cache=_StubCache(jwks))


@pytest.mark.asyncio
async def test_validate_symmetric_alg_rejected(rsa_key, jwks):
    # HS256 token (symmetric) carrying the known kid; must be rejected
    # because only asymmetric algorithms are allowed.
    now = int(time.time())
    token = jwt.encode(
        {"iss": ISSUER, "aud": AUDIENCE, "sub": "u", "iat": now, "exp": now + 3600},
        "shared-secret",
        algorithm="HS256",
        headers={"kid": KID},
    )
    with pytest.raises(UnauthorizedError):
        await oidc.validate_bearer_token(token, settings=_oidc_settings(), jwks_cache=_StubCache(jwks))


@pytest.mark.asyncio
async def test_validate_malformed_jwks_rejected(rsa_key):
    token = _mint(rsa_key)
    with pytest.raises(UnauthorizedError):
        await oidc.validate_bearer_token(token, settings=_oidc_settings(), jwks_cache=_StubCache({}))


@pytest.mark.asyncio
async def test_validate_wrong_signing_key_rejected(jwks):
    # Token signed by a DIFFERENT key than the one published in the JWKS.
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token = _mint(other)
    with pytest.raises(UnauthorizedError):
        await oidc.validate_bearer_token(token, settings=_oidc_settings(), jwks_cache=_StubCache(jwks))


@pytest.mark.asyncio
async def test_validate_entra_mode_extracts_oid(rsa_key, jwks):
    tenant_id = "11111111-1111-1111-1111-111111111111"
    app_id = "22222222-2222-2222-2222-222222222222"
    settings = Settings(
        _env_file=None,
        auth_mode="entra",
        entra_tenant_id=tenant_id,
        entra_app_id=app_id,
    )  # type: ignore[call-arg]
    token = _mint(
        rsa_key,
        issuer=settings.oidc_issuer,
        audience=settings.oidc_audience,
        oid="entra-oid-42",
    )
    principal = await oidc.validate_bearer_token(token, settings=settings, jwks_cache=_StubCache(jwks))
    assert principal == "entra-oid-42"


# --------------------------------------------------------------------------- #
# _extract_principal
# --------------------------------------------------------------------------- #
def test_extract_principal_entra_prefers_oid():
    assert oidc._extract_principal({"oid": "o", "sub": "s"}, "entra") == "o"


def test_extract_principal_entra_falls_back_to_sub():
    assert oidc._extract_principal({"sub": "s"}, "entra") == "s"


def test_extract_principal_oidc_uses_sub():
    assert oidc._extract_principal({"oid": "o", "sub": "s"}, "oidc") == "s"


def test_extract_principal_missing_raises():
    with pytest.raises(UnauthorizedError):
        oidc._extract_principal({}, "oidc")


# --------------------------------------------------------------------------- #
# _extract_bearer
# --------------------------------------------------------------------------- #
def test_extract_bearer_valid():
    assert oidc._extract_bearer("Bearer abc.def.ghi") == "abc.def.ghi"


def test_extract_bearer_case_insensitive_scheme():
    assert oidc._extract_bearer("bearer xyz") == "xyz"


def test_extract_bearer_missing_header():
    assert oidc._extract_bearer(None) is None


def test_extract_bearer_wrong_scheme():
    assert oidc._extract_bearer("Basic abc") is None


def test_extract_bearer_no_token():
    assert oidc._extract_bearer("Bearer ") is None


def test_extract_bearer_single_word():
    assert oidc._extract_bearer("Bearer") is None


# --------------------------------------------------------------------------- #
# JWKSCache
# --------------------------------------------------------------------------- #
def _mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_cache_fresh_hit_does_not_refetch(jwks):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=jwks, headers={"ETag": '"v1"'})

    clock = {"t": 1000.0}
    async with _mock_client(handler) as client:
        cache = oidc.JWKSCache(
            ttl_seconds=300,
            stale_ttl_seconds=300,
            http_client=client,
            clock=lambda: clock["t"],
        )
        await cache.get_jwks("https://issuer.example/jwks")
        clock["t"] += 100  # still within TTL
        await cache.get_jwks("https://issuer.example/jwks")
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_cache_etag_304_refreshes_and_serves(jwks):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json=jwks, headers={"ETag": '"v1"'})
        assert request.headers.get("If-None-Match") == '"v1"'
        return httpx.Response(304)

    clock = {"t": 1000.0}
    async with _mock_client(handler) as client:
        cache = oidc.JWKSCache(
            ttl_seconds=100,
            stale_ttl_seconds=100,
            http_client=client,
            clock=lambda: clock["t"],
        )
        first = await cache.get_jwks("https://issuer.example/jwks")
        clock["t"] += 200  # past TTL -> conditional GET
        second = await cache.get_jwks("https://issuer.example/jwks")
    assert calls["n"] == 2
    assert first == second == jwks


@pytest.mark.asyncio
async def test_cache_serves_stale_on_fetch_failure(jwks):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json=jwks, headers={"ETag": '"v1"'})
        raise httpx.ConnectError("boom")

    clock = {"t": 1000.0}
    async with _mock_client(handler) as client:
        cache = oidc.JWKSCache(
            ttl_seconds=100,
            stale_ttl_seconds=1000,
            http_client=client,
            clock=lambda: clock["t"],
        )
        await cache.get_jwks("https://issuer.example/jwks")
        clock["t"] += 200  # past TTL but within stale window
        served = await cache.get_jwks("https://issuer.example/jwks")
    assert served == jwks


@pytest.mark.asyncio
async def test_cache_hard_fails_when_no_usable_entry():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    async with _mock_client(handler) as client:
        cache = oidc.JWKSCache(
            ttl_seconds=100,
            stale_ttl_seconds=100,
            http_client=client,
            clock=lambda: 1000.0,
        )
        with pytest.raises(UnauthorizedError):
            await cache.get_jwks("https://issuer.example/jwks")


@pytest.mark.asyncio
async def test_cache_stale_expired_hard_fails(jwks):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json=jwks, headers={"ETag": '"v1"'})
        raise httpx.ConnectError("boom")

    clock = {"t": 1000.0}
    async with _mock_client(handler) as client:
        cache = oidc.JWKSCache(
            ttl_seconds=100,
            stale_ttl_seconds=100,
            http_client=client,
            clock=lambda: clock["t"],
        )
        await cache.get_jwks("https://issuer.example/jwks")
        clock["t"] += 1000  # past ttl + stale_ttl
        with pytest.raises(UnauthorizedError):
            await cache.get_jwks("https://issuer.example/jwks")
