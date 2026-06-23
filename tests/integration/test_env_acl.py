"""Real-Postgres integration tests for Phase 2a per-env ACLs (subtask 04).

Covers the DB-touching half of the ACL story (the pure enforcement matrix is
in ``tests/unit/test_rbac_acl.py``):

1. ``bootstrap_admin_on_first_authenticated_env_create`` — the first
   authenticated ``env_create`` seeds ``(env_id, principal, 'admin',
   'bootstrap')`` (ADR 0001 §3).
2. ``env_create_auth_off_seeds_no_acl_row`` — when ``ctx.principal_id`` is
   ``None`` (``AUTH_MODE=none`` / local mode) NO acl row is written. This is
   the load-bearing backward-compat invariant.
3. ``grant_revoke_browse_round_trip`` — ``env_grant`` adds a row, ``env_acls_browse``
   lists it, ``env_revoke`` removes it (returning ``True`` once, ``False`` on a
   second call).
4. ``grant_overwrites_existing_role`` — re-granting a principal upserts the
   role rather than inserting a duplicate (PK is ``(env_id, principal_id)``).
5. ``resolve_ctx_preloads_env_roles`` — ``_resolve_ctx`` populates
   ``ctx.env_roles`` from ``env_acls`` for the authenticated principal when
   ``AUTH_MODE != none``, which is what ``rbac.require`` then enforces against.

``clean_db`` does not truncate ``environments`` / ``env_acls``; each test owns
unique ``env_id`` / ``principal_id`` values so rows never collide, and removes
its own ``env_acls`` rows behind itself.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest
from memory_mcp_schemas.envs import (
    EnvCreateRequest,
    EnvGrantRequest,
    EnvRevokeRequest,
)
from sqlalchemy import text

from memory_mcp import envs as envs_mod
from memory_mcp import mcp_app
from memory_mcp.config import Settings
from memory_mcp.db.models import Agent
from memory_mcp.errors import LastAdminError
from memory_mcp.identity import AgentContext

from .conftest import (
    AsyncSessionFactory,
    SessionPairFactory,
    reset_session_factory,
    routed_session_scope,
    use_session_factory,
)

pytestmark = pytest.mark.integration


def _settings() -> Settings:
    return Settings(graph_backend="postgres")


async def _mk_agent(factory: AsyncSessionFactory) -> UUID:
    agent_id = uuid4()
    async with factory() as session:
        session.add(Agent(id=agent_id, name=f"acl-agent-{agent_id.hex[:8]}"))
        await session.commit()
    return agent_id


async def _acl_rows(factory: AsyncSessionFactory, env_id: UUID) -> list[dict[str, object]]:
    async with factory() as session:
        result = await session.execute(
            text(
                "SELECT principal_id, role, granted_by FROM env_acls "
                "WHERE env_id = :e ORDER BY granted_at, principal_id"
            ),
            {"e": env_id},
        )
        return [dict(r._mapping) for r in result]


async def _purge_acls(factory: AsyncSessionFactory, env_id: UUID) -> None:
    async with factory() as session:
        await session.execute(text("DELETE FROM env_acls WHERE env_id = :e"), {"e": env_id})
        await session.commit()


@pytest.fixture
async def routed_envs(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """Route ``envs`` module's ``session_scope`` through the test factory."""
    monkeypatch.setattr(envs_mod, "session_scope", routed_session_scope)
    yield


# ---------------------------------------------------------------------------
# 1. Bootstrap admin on first authenticated env_create
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bootstrap_admin_on_first_authenticated_env_create(
    routed_envs: None,
    postgres_session_factories: SessionPairFactory,
    clean_db: None,
) -> None:
    factory, _ = postgres_session_factories()
    agent_id = await _mk_agent(factory)
    principal = f"user-alice-{uuid4().hex[:8]}"
    ctx = AgentContext(agent_id=agent_id, principal_id=principal, attached_env_ids=[])

    token = use_session_factory(factory)
    try:
        resp = await envs_mod.env_create(
            EnvCreateRequest(name=f"acl-boot-{uuid4().hex[:8]}", kind="test"),
            ctx=ctx,
            settings=_settings(),
        )
        rows = await _acl_rows(factory, resp.id)
    finally:
        await _purge_acls(factory, resp.id)
        reset_session_factory(token)

    # Exactly one row, and it is the bootstrap admin grant for the caller.
    assert len(rows) == 1, "first authenticated env_create must seed exactly one ACL row"
    assert rows[0] == {"principal_id": principal, "role": "admin", "granted_by": "bootstrap"}


# ---------------------------------------------------------------------------
# 2. AUTH_MODE=none / no principal — no ACL row (backward-compat invariant)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_env_create_auth_off_seeds_no_acl_row(
    routed_envs: None,
    postgres_session_factories: SessionPairFactory,
    clean_db: None,
) -> None:
    """When the caller carries no principal (local mode), ``env_create`` must
    NOT seed an ACL row — local-dev / CI keep the unauthenticated semantics."""
    factory, _ = postgres_session_factories()
    agent_id = await _mk_agent(factory)
    ctx = AgentContext(agent_id=agent_id, principal_id=None, attached_env_ids=[])

    token = use_session_factory(factory)
    try:
        resp = await envs_mod.env_create(
            EnvCreateRequest(name=f"acl-local-{uuid4().hex[:8]}", kind="test"),
            ctx=ctx,
            settings=_settings(),
        )
        rows = await _acl_rows(factory, resp.id)
    finally:
        await _purge_acls(factory, resp.id)
        reset_session_factory(token)

    # The env was created (positive) but no ACL row was seeded (negative).
    assert resp.id is not None
    assert rows == [], "AUTH_MODE=none / no principal must not seed any env_acls row"


# ---------------------------------------------------------------------------
# 3. grant → browse → revoke round-trip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_grant_revoke_browse_round_trip(
    routed_envs: None,
    postgres_session_factories: SessionPairFactory,
    clean_db: None,
) -> None:
    factory, _ = postgres_session_factories()
    agent_id = await _mk_agent(factory)
    admin_principal = f"user-admin-{uuid4().hex[:8]}"
    bob = f"user-bob-{uuid4().hex[:8]}"
    ctx = AgentContext(agent_id=agent_id, principal_id=admin_principal, attached_env_ids=[])

    token = use_session_factory(factory)
    env_id: UUID | None = None
    try:
        created = await envs_mod.env_create(
            EnvCreateRequest(name=f"acl-rt-{uuid4().hex[:8]}", kind="test"),
            ctx=ctx,
            settings=_settings(),
        )
        env_id = created.id

        grant = await envs_mod.env_grant(
            EnvGrantRequest(env_id=env_id, principal_id=bob, role="writer"),
            ctx=ctx,
        )
        assert grant.role == "writer"
        assert grant.granted_by == admin_principal, "granted_by records the acting principal, not 'bootstrap'"

        browsed = await envs_mod.env_acls_browse(env_id, ctx=ctx)
        principals = {r.principal_id: r.role for r in browsed}
        # Positive: both the bootstrap admin and the freshly-granted writer are present.
        assert principals == {admin_principal: "admin", bob: "writer"}

        removed_first = await envs_mod.env_revoke(EnvRevokeRequest(env_id=env_id, principal_id=bob), ctx=ctx)
        removed_again = await envs_mod.env_revoke(EnvRevokeRequest(env_id=env_id, principal_id=bob), ctx=ctx)
        assert removed_first is True, "revoking an existing grant returns True"
        assert removed_again is False, "revoking a non-existent grant returns False (idempotent)"

        after = {r.principal_id for r in await envs_mod.env_acls_browse(env_id, ctx=ctx)}
        # Positive: admin remains; Negative: bob is gone.
        assert admin_principal in after
        assert bob not in after
    finally:
        if env_id is not None:
            await _purge_acls(factory, env_id)
        reset_session_factory(token)


# ---------------------------------------------------------------------------
# 4. re-grant upserts the role (no duplicate row)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_grant_overwrites_existing_role(
    routed_envs: None,
    postgres_session_factories: SessionPairFactory,
    clean_db: None,
) -> None:
    factory, _ = postgres_session_factories()
    agent_id = await _mk_agent(factory)
    admin_principal = f"user-admin-{uuid4().hex[:8]}"
    carol = f"user-carol-{uuid4().hex[:8]}"
    ctx = AgentContext(agent_id=agent_id, principal_id=admin_principal, attached_env_ids=[])

    token = use_session_factory(factory)
    env_id: UUID | None = None
    try:
        created = await envs_mod.env_create(
            EnvCreateRequest(name=f"acl-up-{uuid4().hex[:8]}", kind="test"),
            ctx=ctx,
            settings=_settings(),
        )
        env_id = created.id

        await envs_mod.env_grant(EnvGrantRequest(env_id=env_id, principal_id=carol, role="reader"), ctx=ctx)
        upserted = await envs_mod.env_grant(EnvGrantRequest(env_id=env_id, principal_id=carol, role="writer"), ctx=ctx)
        assert upserted.role == "writer"

        carol_rows = [r for r in await _acl_rows(factory, env_id) if r["principal_id"] == carol]
        # Positive: role is the latest write; Negative: no duplicate (PK collapses it).
        assert len(carol_rows) == 1, "re-grant must upsert, not insert a duplicate row"
        assert carol_rows[0]["role"] == "writer"
    finally:
        if env_id is not None:
            await _purge_acls(factory, env_id)
        reset_session_factory(token)


# ---------------------------------------------------------------------------
# 5. _resolve_ctx preloads env_roles when auth is on
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_ctx_preloads_env_roles_when_auth_on(
    monkeypatch: pytest.MonkeyPatch,
    routed_envs: None,
    postgres_session_factories: SessionPairFactory,
    clean_db: None,
) -> None:
    """``_resolve_ctx`` overlays ``ctx.env_roles`` from ``env_acls`` for the
    authenticated principal — the in-memory map ``rbac.require`` enforces.

    Also asserts the negative: roles granted to a *different* principal are
    not leaked into this caller's context.
    """
    from memory_mcp import auth as auth_mod

    factory, _ = postgres_session_factories()
    agent_id = await _mk_agent(factory)
    principal = f"user-dave-{uuid4().hex[:8]}"
    stranger = f"user-eve-{uuid4().hex[:8]}"
    admin_ctx = AgentContext(agent_id=agent_id, principal_id=principal, attached_env_ids=[])

    # Route both the envs module and mcp_app's session_scope to the test DB.
    monkeypatch.setattr(mcp_app, "session_scope", routed_session_scope)

    # Avoid the default-agent file/DB bootstrap: stub the identity resolver so
    # _resolve_ctx's only DB work is the env_roles preload select under test.
    class _FakeResolver:
        async def resolve(self, *, agent_id_header, agent_name_header, session_id_header):
            return AgentContext(agent_id=agent_id, agent_name="dave")

    monkeypatch.setattr(mcp_app, "get_identity_resolver", lambda settings: _FakeResolver())

    settings = Settings(
        auth_mode="oidc",
        oidc_issuer="https://issuer.example/",
        oidc_audience="api://memory-mcp",
    )

    token = use_session_factory(factory)
    env_a: UUID | None = None
    env_b: UUID | None = None
    principal_token = auth_mod.principal_var.set(principal)
    try:
        created_a = await envs_mod.env_create(
            EnvCreateRequest(name=f"acl-pre-a-{uuid4().hex[:8]}", kind="test"), ctx=admin_ctx, settings=_settings()
        )
        created_b = await envs_mod.env_create(
            EnvCreateRequest(name=f"acl-pre-b-{uuid4().hex[:8]}", kind="test"), ctx=admin_ctx, settings=_settings()
        )
        env_a, env_b = created_a.id, created_b.id

        # dave: admin on A (bootstrap), writer on B (explicit grant).
        # Grant a co-admin on B first so downgrading dave to writer does not
        # trip the last-admin lockout guard (B must always keep an admin).
        await envs_mod.env_grant(EnvGrantRequest(env_id=env_b, principal_id=stranger, role="admin"), ctx=admin_ctx)
        await envs_mod.env_grant(EnvGrantRequest(env_id=env_b, principal_id=principal, role="writer"), ctx=admin_ctx)
        # A grant for an unrelated principal that must NOT bleed into dave's ctx.
        await envs_mod.env_grant(EnvGrantRequest(env_id=env_a, principal_id=stranger, role="reader"), ctx=admin_ctx)

        resolved = await mcp_app._resolve_ctx(agent_id=agent_id, attached_env_ids=None, settings=settings)
    finally:
        auth_mod.principal_var.reset(principal_token)
        if env_a is not None:
            await _purge_acls(factory, env_a)
        if env_b is not None:
            await _purge_acls(factory, env_b)
        reset_session_factory(token)

    assert resolved.principal_id == principal
    # Positive: dave's two grants are present with the right roles.
    assert resolved.env_roles == {env_a: "admin", env_b: "writer"}
    # Negative: env_a resolves to dave's *admin* grant, not the stranger's
    # reader grant on the same env — principal scoping holds.
    assert resolved.env_roles[env_a] == "admin"


# ---------------------------------------------------------------------------
# 6. Fix 1 — bootstrap admin seed is ATOMIC with the env insert
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bootstrap_admin_seed_atomic_with_env(
    monkeypatch: pytest.MonkeyPatch,
    routed_envs: None,
    postgres_session_factories: SessionPairFactory,
    clean_db: None,
) -> None:
    """The bootstrap ``admin`` ACL row is seeded in the SAME transaction as the
    ``environments`` insert. If the ACL seed fails, the env insert must roll
    back too — no orphan env without an admin can ever be committed.

    We simulate a mid-bootstrap failure by making ``EnvAcl(...)`` raise after
    the ``Environment`` row has already been flushed inside ``create_env``. A
    regression that split the seed back into a separate ``session_scope`` would
    commit the env first and leave a row behind — this asserts it does not.
    """
    factory, _ = postgres_session_factories()
    agent_id = await _mk_agent(factory)
    principal = f"user-frank-{uuid4().hex[:8]}"
    ctx = AgentContext(agent_id=agent_id, principal_id=principal, attached_env_ids=[])
    env_name = f"acl-atomic-{uuid4().hex[:8]}"

    class _SeedBoom(RuntimeError):
        pass

    def _raise(*_a: object, **_k: object) -> object:
        raise _SeedBoom("simulated env_acls insert failure")

    # ``create_env`` references the module-global ``EnvAcl`` symbol.
    monkeypatch.setattr(envs_mod, "EnvAcl", _raise)

    token = use_session_factory(factory)
    try:
        with pytest.raises(_SeedBoom):
            await envs_mod.env_create(
                EnvCreateRequest(name=env_name, kind="test"),
                ctx=ctx,
                settings=_settings(),
            )

        async with factory() as session:
            env_count = (
                await session.execute(
                    text("SELECT count(*) FROM environments WHERE name = :n"),
                    {"n": env_name},
                )
            ).scalar()
    finally:
        reset_session_factory(token)

    # The failed bootstrap rolled the shared transaction back: the env was
    # never committed (atomic), so no orphan env exists.
    assert env_count == 0, "env must NOT persist when its bootstrap admin seed fails (atomic)"


# ---------------------------------------------------------------------------
# 7. Fix 2a — last-admin revoke is rejected (lockout guard)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_revoke_last_admin_rejected(
    routed_envs: None,
    postgres_session_factories: SessionPairFactory,
    clean_db: None,
) -> None:
    """Revoking the sole remaining ``admin`` raises :class:`LastAdminError`;
    revoking a non-last admin (after a second admin exists) succeeds. Proves
    both the negative guard and that the guard does not over-block."""
    factory, _ = postgres_session_factories()
    agent_id = await _mk_agent(factory)
    alice = f"user-alice-{uuid4().hex[:8]}"
    bob = f"user-bob-{uuid4().hex[:8]}"
    ctx = AgentContext(agent_id=agent_id, principal_id=alice, attached_env_ids=[])

    token = use_session_factory(factory)
    env_id: UUID | None = None
    try:
        created = await envs_mod.env_create(
            EnvCreateRequest(name=f"acl-rla-{uuid4().hex[:8]}", kind="test"),
            ctx=ctx,
            settings=_settings(),
        )
        env_id = created.id  # alice is the bootstrap admin (sole admin)

        # Negative: revoking the last admin is rejected with code LAST_ADMIN.
        with pytest.raises(LastAdminError) as excinfo:
            await envs_mod.env_revoke(EnvRevokeRequest(env_id=env_id, principal_id=alice), ctx=ctx)
        assert excinfo.value.code == "LAST_ADMIN"

        # The rejected op rolled back: alice is still the admin.
        rows = await _acl_rows(factory, env_id)
        assert any(r["principal_id"] == alice and r["role"] == "admin" for r in rows), (
            "rejected last-admin revoke must leave the admin row intact"
        )

        # Add a second admin, then revoking alice is allowed (env keeps an admin).
        await envs_mod.env_grant(EnvGrantRequest(env_id=env_id, principal_id=bob, role="admin"), ctx=ctx)
        removed = await envs_mod.env_revoke(EnvRevokeRequest(env_id=env_id, principal_id=alice), ctx=ctx)
        assert removed is True, "revoking a non-last admin must succeed"

        remaining = {r["principal_id"]: r["role"] for r in await _acl_rows(factory, env_id)}
        # Positive: bob remains admin; Negative: alice is gone.
        assert remaining == {bob: "admin"}
    finally:
        if env_id is not None:
            await _purge_acls(factory, env_id)
        reset_session_factory(token)


# ---------------------------------------------------------------------------
# 8. Fix 2b — last-admin downgrade-via-regrant is rejected (lockout guard)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_downgrade_last_admin_via_regrant_rejected(
    routed_envs: None,
    postgres_session_factories: SessionPairFactory,
    clean_db: None,
) -> None:
    """Re-granting the sole ``admin`` a lesser role raises
    :class:`LastAdminError`; the same downgrade is allowed once a second admin
    exists. Covers the upsert path of the last-admin guard."""
    factory, _ = postgres_session_factories()
    agent_id = await _mk_agent(factory)
    alice = f"user-alice-{uuid4().hex[:8]}"
    bob = f"user-bob-{uuid4().hex[:8]}"
    ctx = AgentContext(agent_id=agent_id, principal_id=alice, attached_env_ids=[])

    token = use_session_factory(factory)
    env_id: UUID | None = None
    try:
        created = await envs_mod.env_create(
            EnvCreateRequest(name=f"acl-dla-{uuid4().hex[:8]}", kind="test"),
            ctx=ctx,
            settings=_settings(),
        )
        env_id = created.id  # alice sole admin

        # Negative: downgrading the last admin to writer is rejected.
        with pytest.raises(LastAdminError) as excinfo:
            await envs_mod.env_grant(EnvGrantRequest(env_id=env_id, principal_id=alice, role="writer"), ctx=ctx)
        assert excinfo.value.code == "LAST_ADMIN"

        rows = {r["principal_id"]: r["role"] for r in await _acl_rows(factory, env_id)}
        assert rows == {alice: "admin"}, "rejected downgrade must leave alice as admin"

        # Add a second admin, then downgrading alice to writer is allowed.
        await envs_mod.env_grant(EnvGrantRequest(env_id=env_id, principal_id=bob, role="admin"), ctx=ctx)
        upserted = await envs_mod.env_grant(EnvGrantRequest(env_id=env_id, principal_id=alice, role="writer"), ctx=ctx)
        assert upserted.role == "writer", "downgrading a non-last admin must succeed"

        final = {r["principal_id"]: r["role"] for r in await _acl_rows(factory, env_id)}
        # Positive: alice is now writer; bob is the remaining admin.
        assert final == {alice: "writer", bob: "admin"}
    finally:
        if env_id is not None:
            await _purge_acls(factory, env_id)
        reset_session_factory(token)


# ---------------------------------------------------------------------------
# 9. Fix 3 — E2E enforcement: reader denied write, allowed search
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_reader_denied_write_allowed_search(
    monkeypatch: pytest.MonkeyPatch,
    routed_envs: None,
    postgres_session_factories: SessionPairFactory,
    clean_db: None,
) -> None:
    """End-to-end (``AUTH_MODE != none``): a principal holding only ``reader``
    on env A is denied ``mem_write`` (``FORBIDDEN_ENV``) but ``mem_search`` on A
    succeeds. Proves the ``_resolve_ctx`` ``env_roles`` preload and the
    call-site ``env_id`` types line up at runtime through the real tools — not
    just in ``rbac.require`` isolation."""
    from memory_mcp_schemas.memories import MemoryWriteRequest
    from memory_mcp_schemas.search import MemorySearchRequest

    from memory_mcp import auth as auth_mod
    from memory_mcp import config as config_mod
    from memory_mcp import memories as memories_mod
    from memory_mcp.db.types import MemoryKind
    from memory_mcp.errors import ForbiddenEnvError
    from memory_mcp.search import api as search_api_mod

    factory, _ = postgres_session_factories()
    agent_id = await _mk_agent(factory)
    alice = f"user-alice-{uuid4().hex[:8]}"
    bob = f"user-bob-{uuid4().hex[:8]}"

    auth_settings = Settings(
        auth_mode="oidc",
        oidc_issuer="https://issuer.example/",
        oidc_audience="api://memory-mcp",
        graph_backend="postgres",
    )

    # Route every DB-touching module to the test factory and turn auth ON so
    # ``rbac.require`` enforces (it reads ``config.get_settings()`` internally).
    monkeypatch.setattr(envs_mod, "session_scope", routed_session_scope)
    monkeypatch.setattr(memories_mod, "session_scope", routed_session_scope)
    monkeypatch.setattr(search_api_mod, "session_scope", routed_session_scope)
    monkeypatch.setattr(mcp_app, "session_scope", routed_session_scope)
    monkeypatch.setattr(config_mod, "get_settings", lambda: auth_settings)

    # Stub identity resolution so ``_resolve_ctx``'s only DB work is the
    # env_roles preload under test.
    class _FakeResolver:
        async def resolve(
            self,
            *,
            agent_id_header: object,
            agent_name_header: object,
            session_id_header: object,
        ) -> AgentContext:
            return AgentContext(agent_id=agent_id, agent_name="bob")

    monkeypatch.setattr(mcp_app, "get_identity_resolver", lambda settings: _FakeResolver())

    token = use_session_factory(factory)
    env_a: UUID | None = None
    try:
        # alice creates env A (becomes bootstrap admin) and seeds a memory.
        alice_ctx = AgentContext(agent_id=agent_id, principal_id=alice, attached_env_ids=[])
        created = await envs_mod.env_create(
            EnvCreateRequest(name=f"acl-e2e-{uuid4().hex[:8]}", kind="test"),
            ctx=alice_ctx,
            settings=auth_settings,
        )
        env_a = created.id
        # alice's in-memory roles (as _resolve_ctx would preload) so her own
        # admin write passes the gate.
        alice_ctx.env_roles[env_a] = "admin"
        seeded = await memories_mod.memory_write(
            MemoryWriteRequest(kind=MemoryKind.fact, title="seed", body="seeded by admin", env_id=env_a),
            ctx=alice_ctx,
            settings=auth_settings,
        )

        # Grant bob reader on A.
        await envs_mod.env_grant(EnvGrantRequest(env_id=env_a, principal_id=bob, role="reader"), ctx=alice_ctx)

        # Build bob's ctx through the REAL _resolve_ctx preload path.
        bob_token = auth_mod.principal_var.set(bob)
        try:
            bob_ctx = await mcp_app._resolve_ctx(agent_id=agent_id, attached_env_ids=None, settings=auth_settings)
        finally:
            auth_mod.principal_var.reset(bob_token)
        assert bob_ctx.principal_id == bob
        assert bob_ctx.env_roles == {env_a: "reader"}, "preload must reflect bob's single reader grant"

        # Negative: a reader's mem_write to A is FORBIDDEN_ENV.
        with pytest.raises(ForbiddenEnvError) as excinfo:
            await memories_mod.memory_write(
                MemoryWriteRequest(kind=MemoryKind.fact, title="nope", body="reader cannot write", env_id=env_a),
                ctx=bob_ctx,
                settings=auth_settings,
            )
        assert excinfo.value.code == "FORBIDDEN_ENV"

        # Positive: a reader's mem_search on A succeeds and returns the memory.
        result = await search_api_mod.memory_search(
            MemorySearchRequest(mode="id", ids=[seeded.id], env_ids=[env_a]),
            ctx=bob_ctx,
            settings=auth_settings,
        )
        assert seeded.id in {h.memory.id for h in result.hits}, "reader must be able to search env A"
    finally:
        if env_a is not None:
            await _purge_acls(factory, env_a)
        reset_session_factory(token)
