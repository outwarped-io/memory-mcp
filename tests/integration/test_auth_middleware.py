"""Integration tests for :class:`AuthMiddleware` against a live Starlette app.

These exercise the full request path — header extraction, JWKS-backed bearer
validation, principal contextvar plumbing, and the 401 fast-paths — without a
Postgres container. A minimal standalone Starlette app with a single route is
wired with ``AuthMiddleware`` and an injected ``_StubCache`` so no real IdP /
JWKS endpoint is contacted.
"""

from __future__ import annotations

import json
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from memory_mcp.auth.oidc import AuthMiddleware, current_principal
from memory_mcp.config import Settings

ISSUER = "https://issuer.example/"
AUDIENCE = "api://memory-mcp"
KID = "test-key-1"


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


class _StubCache:
    """Duck-typed JWKS cache that returns a fixed key set without HTTP."""

    def __init__(self, jwks: dict) -> None:
        self._jwks = jwks

    async def get_jwks(self, url: str) -> dict:
        return self._jwks


def _oidc_settings(**overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        auth_mode="oidc",
        oidc_issuer=ISSUER,
        oidc_audience=AUDIENCE,
        **overrides,
    )


def _build_app(jwks: dict) -> Starlette:
    async def whoami(request):  # noqa: ANN001, ANN202
        return JSONResponse({"principal": current_principal()})

    app = Starlette(routes=[Route("/whoami", whoami)])
    app.add_middleware(
        AuthMiddleware,
        settings=_oidc_settings(),
        jwks_cache=_StubCache(jwks),
    )
    return app


def test_missing_authorization_header_returns_401(jwks: dict) -> None:
    client = TestClient(_build_app(jwks))
    response = client.get("/whoami")
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert response.json()["error"]["code"] == "UNAUTHORIZED"


def test_invalid_token_returns_401(jwks: dict) -> None:
    client = TestClient(_build_app(jwks))
    response = client.get(
        "/whoami",
        headers={"Authorization": "Bearer not-a-real-jwt"},
    )
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert response.json()["error"]["code"] == "UNAUTHORIZED"


def test_valid_token_sets_principal(rsa_key: rsa.RSAPrivateKey, jwks: dict) -> None:
    client = TestClient(_build_app(jwks))
    token = _mint(rsa_key)
    response = client.get(
        "/whoami",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    assert response.json()["principal"] == "user-123"
