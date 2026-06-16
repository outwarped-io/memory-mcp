"""Unit tests for config + lifecycle helpers."""

from __future__ import annotations

import os
from unittest import mock

import pytest

from memory_mcp.config import Settings, get_settings
from memory_mcp.db.types import (
    MemoryStatus,
    is_valid_transition,
)


def test_settings_defaults_match_env_example() -> None:
    """The defaults shipped in code should be safe even with no .env file."""
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.embedder == "local"
    assert s.embedding_model_id == "all-MiniLM-L6-v2"
    assert s.vector_backend == "qdrant"
    assert s.graph_backend == "neo4j"
    assert s.mcp_http_port == 8080


def test_settings_env_override() -> None:
    with mock.patch.dict(
        os.environ,
        {
            "EMBEDDER": "azure_openai",
            "EMBEDDING_MODEL_ID": "text-embedding-3-small",
            "MCP_HTTP_PORT": "9090",
            "VECTOR_BACKEND": "pgvector",
        },
        clear=False,
    ):
        s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.embedder == "azure_openai"
    assert s.embedding_model_id == "text-embedding-3-small"
    assert s.mcp_http_port == 9090
    assert s.vector_backend == "pgvector"


def test_settings_rejects_invalid_embedder() -> None:
    with (
        mock.patch.dict(os.environ, {"EMBEDDER": "totally_made_up"}, clear=False),
        pytest.raises(ValueError),
    ):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_settings_rejects_negative_dream_salience_weights() -> None:
    """``dream_salience_*`` weights have ``ge=0`` constraints to prevent
    operator-misconfigurations that would invert semantics (e.g. a
    negative ``w_negative`` would *reward* negative feedback)."""
    for var in (
        "DREAM_SALIENCE_W_ACCESS",
        "DREAM_SALIENCE_W_NEGATIVE",
        "DREAM_SALIENCE_PINNED_BONUS",
        "DREAM_SALIENCE_VERIFIED_BONUS",
    ):
        with (
            mock.patch.dict(os.environ, {var: "-0.1"}, clear=False),
            pytest.raises(ValueError),
        ):
            Settings(_env_file=None)  # type: ignore[call-arg]


def test_settings_rejects_zero_recency_tau() -> None:
    """``recency_tau`` and ``verified_tau`` must be strictly positive
    (used as denominators in ``exp(-Δt / τ)``)."""
    for var in (
        "DREAM_SALIENCE_RECENCY_TAU_SECONDS",
        "DREAM_SALIENCE_VERIFIED_TAU_SECONDS",
    ):
        with (
            mock.patch.dict(os.environ, {var: "0"}, clear=False),
            pytest.raises(ValueError),
        ):
            Settings(_env_file=None)  # type: ignore[call-arg]


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    a = get_settings()
    b = get_settings()
    assert a is b
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Auth config invariants (Phase 2a — AUTH_MODE none/oidc/entra).
# ---------------------------------------------------------------------------


def test_auth_mode_defaults_to_none() -> None:
    """With no auth env vars, ``auth_mode`` is ``none`` and JWKS is unset."""
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.auth_mode == "none"
    assert s.resolved_jwks_url is None


def test_auth_entra_preset_derives_issuer_and_audience() -> None:
    """``entra`` mode auto-derives issuer + audience from tenant + app IDs."""
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        auth_mode="entra",
        entra_tenant_id="11111111-1111-1111-1111-111111111111",
        entra_app_id="22222222-2222-2222-2222-222222222222",
    )
    assert s.oidc_issuer == ("https://login.microsoftonline.com/11111111-1111-1111-1111-111111111111/v2.0")
    assert s.oidc_audience == "api://22222222-2222-2222-2222-222222222222"
    assert s.resolved_jwks_url == (
        "https://login.microsoftonline.com/11111111-1111-1111-1111-111111111111/v2.0/.well-known/jwks.json"
    )


def test_auth_entra_does_not_override_explicit_issuer_audience() -> None:
    """Explicit issuer/audience survive entra-preset derivation."""
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        auth_mode="entra",
        entra_tenant_id="11111111-1111-1111-1111-111111111111",
        entra_app_id="22222222-2222-2222-2222-222222222222",
        oidc_issuer="https://issuer.example/",
        oidc_audience="api://custom",
    )
    assert s.oidc_issuer == "https://issuer.example/"
    assert s.oidc_audience == "api://custom"


def test_auth_entra_missing_tenant_and_app_raises() -> None:
    with pytest.raises(ValueError, match="auth_mode='entra' requires"):
        Settings(_env_file=None, auth_mode="entra")  # type: ignore[call-arg]


def test_auth_entra_missing_app_id_raises() -> None:
    with pytest.raises(ValueError, match="entra_app_id"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            auth_mode="entra",
            entra_tenant_id="11111111-1111-1111-1111-111111111111",
        )


def test_auth_oidc_requires_issuer_and_audience() -> None:
    with pytest.raises(ValueError, match="auth_mode='oidc' requires"):
        Settings(_env_file=None, auth_mode="oidc")  # type: ignore[call-arg]


def test_auth_oidc_missing_audience_raises() -> None:
    with pytest.raises(ValueError, match="oidc_audience"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            auth_mode="oidc",
            oidc_issuer="https://issuer.example/",
        )


def test_auth_oidc_resolved_jwks_url_from_issuer() -> None:
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        auth_mode="oidc",
        oidc_issuer="https://issuer.example/",
        oidc_audience="api://memory-mcp",
    )
    assert s.resolved_jwks_url == "https://issuer.example/.well-known/jwks.json"


def test_auth_oidc_jwks_url_override_wins() -> None:
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        auth_mode="oidc",
        oidc_issuer="https://issuer.example/",
        oidc_audience="api://memory-mcp",
        oidc_jwks_url="https://issuer.example/custom/jwks",
    )
    assert s.resolved_jwks_url == "https://issuer.example/custom/jwks"


def test_auth_mode_env_override() -> None:
    """``AUTH_MODE`` + OIDC knobs bind from the environment."""
    with mock.patch.dict(
        os.environ,
        {
            "AUTH_MODE": "oidc",
            "OIDC_ISSUER": "https://env-issuer.example/",
            "OIDC_AUDIENCE": "api://from-env",
        },
        clear=False,
    ):
        s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.auth_mode == "oidc"
    assert s.oidc_issuer == "https://env-issuer.example/"
    assert s.oidc_audience == "api://from-env"


def test_auth_rejects_invalid_mode() -> None:
    with (
        mock.patch.dict(os.environ, {"AUTH_MODE": "totally_made_up"}, clear=False),
        pytest.raises(ValueError),
    ):
        Settings(_env_file=None)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Lifecycle transition matrix — must mirror design.md / migration CHECKs.
# ---------------------------------------------------------------------------

# Each (src, dst, expected) triple. Idempotent (src==dst) always True.
TRANSITIONS = [
    # proposed → ...
    (MemoryStatus.proposed, MemoryStatus.active, True),
    (MemoryStatus.proposed, MemoryStatus.archived, False),
    (MemoryStatus.proposed, MemoryStatus.retired, True),
    (MemoryStatus.proposed, MemoryStatus.stale, False),
    (MemoryStatus.proposed, MemoryStatus.superseded, False),
    # active → ...
    (MemoryStatus.active, MemoryStatus.stale, True),
    (MemoryStatus.active, MemoryStatus.archived, True),
    (MemoryStatus.active, MemoryStatus.superseded, True),
    (MemoryStatus.active, MemoryStatus.retired, True),
    (MemoryStatus.active, MemoryStatus.proposed, False),
    # stale → ...
    (MemoryStatus.stale, MemoryStatus.active, True),
    (MemoryStatus.stale, MemoryStatus.archived, True),
    (MemoryStatus.stale, MemoryStatus.superseded, True),
    (MemoryStatus.stale, MemoryStatus.retired, True),
    (MemoryStatus.stale, MemoryStatus.proposed, False),
    # archived → ...
    (MemoryStatus.archived, MemoryStatus.active, True),
    (MemoryStatus.archived, MemoryStatus.superseded, True),
    (MemoryStatus.archived, MemoryStatus.retired, True),
    (MemoryStatus.archived, MemoryStatus.stale, False),
    # superseded → ...
    (MemoryStatus.superseded, MemoryStatus.retired, True),
    (MemoryStatus.superseded, MemoryStatus.active, False),
    (MemoryStatus.superseded, MemoryStatus.stale, False),
    (MemoryStatus.superseded, MemoryStatus.archived, False),
    # retired is terminal
    (MemoryStatus.retired, MemoryStatus.active, False),
    (MemoryStatus.retired, MemoryStatus.archived, False),
    (MemoryStatus.retired, MemoryStatus.proposed, False),
    (MemoryStatus.retired, MemoryStatus.stale, False),
    (MemoryStatus.retired, MemoryStatus.superseded, False),
]


@pytest.mark.parametrize("src,dst,allowed", TRANSITIONS)
def test_lifecycle_transition_matrix(src: MemoryStatus, dst: MemoryStatus, allowed: bool) -> None:
    assert is_valid_transition(src, dst) is allowed


@pytest.mark.parametrize("status", list(MemoryStatus))
def test_lifecycle_idempotent(status: MemoryStatus) -> None:
    assert is_valid_transition(status, status) is True
