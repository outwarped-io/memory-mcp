"""Pydantic schemas for the envs tool surface (extracted from server module envs)."""

from __future__ import annotations

import datetime as dt
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from memory_mcp_schemas._env_refs import validate_required_env_ref_pair


class EnvCreateRequest(BaseModel):
    """Input schema for ``env_create``.

    ``default_embedding_model_id`` is required by the schema but the tool
    layer fills it from settings if absent.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    kind: str | None = Field(default=None, max_length=64)
    retention_policy: dict[str, Any] = Field(default_factory=dict)
    default_embedding_model_id: str | None = Field(default=None, max_length=200)


class EnvResponse(BaseModel):
    """Wire shape for an environment row."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    kind: str | None
    retention_policy: dict[str, Any]
    default_embedding_model_id: str
    created_at: Any  # datetime — kept as Any to avoid pydantic tz coercion in v1
    status: str = "active"
    deleted_at: dt.datetime | None = None


class AttachedEnvsResponse(BaseModel):
    """Wire shape returned by attach / detach / list-attached."""

    session_id: UUID
    attached: list[EnvResponse]


class EnvGrantRequest(BaseModel):
    """Input schema for ``env_grant`` — assign a principal a role on an env.

    ``role`` is the granted-role vocabulary (``admin`` / ``writer`` / ``reader``),
    distinct from the required-action vocabulary used by ``rbac.require``.

    The env is referenced by ``env_id`` OR its friendly ``env_name`` twin
    (mutually exclusive; exactly one required), matching the other env-mutating
    request schemas. The tool wrapper resolves ``env_name`` → ``env_id`` before
    the domain layer runs.
    """

    model_config = ConfigDict(extra="forbid")

    env_id: UUID | None = None
    env_name: str | None = None
    principal_id: str = Field(min_length=1, max_length=400)
    role: str = Field(pattern="^(admin|writer|reader)$")

    @model_validator(mode="after")
    def _validate_env_refs(self) -> "EnvGrantRequest":
        return validate_required_env_ref_pair(self)


class EnvRevokeRequest(BaseModel):
    """Input schema for ``env_revoke`` — remove a principal's ACL row on an env.

    The env is referenced by ``env_id`` OR its friendly ``env_name`` twin
    (mutually exclusive; exactly one required).
    """

    model_config = ConfigDict(extra="forbid")

    env_id: UUID | None = None
    env_name: str | None = None
    principal_id: str = Field(min_length=1, max_length=400)

    @model_validator(mode="after")
    def _validate_env_refs(self) -> "EnvRevokeRequest":
        return validate_required_env_ref_pair(self)


class EnvAclResponse(BaseModel):
    """Wire shape for a single ``env_acls`` row."""

    model_config = ConfigDict(from_attributes=True)

    env_id: UUID
    principal_id: str
    role: str
    granted_at: Any  # datetime — kept as Any to avoid pydantic tz coercion in v1
    granted_by: str
