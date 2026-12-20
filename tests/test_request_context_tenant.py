"""Regression tests: tenant / actor context must reach sync route handlers.

FastAPI runs every sync (``def``) dependency and endpoint in its own threadpool
call, each with a *copy* of the request's context. A ContextVar set inside the
sync ``get_current_user`` dependency therefore never reaches the sync endpoint,
so services saw ``get_current_tenant() is None`` and every write failed with
"No tenant context found" unless the client also sent ``X-Tenant-ID``.

The fix binds tenant and actor from the verified bearer token in
:class:`RequestContextMiddleware`, before the route runs. These tests build a
tiny app with sync handlers to reproduce the exact threadpool behaviour.
"""

from __future__ import annotations

import uuid

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.api.middleware.request_context import RequestContextMiddleware
from app.core.security import create_access_token
from app.db.tenant import (
    get_current_tenant,
    get_current_user_id,
    reset_current_tenant,
    set_current_tenant,
)


def _sync_dependency() -> None:
    """Stand-in for a sync auth dependency running in its own thread."""
    return None


def _build_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/ctx")
    def read_context(_: None = Depends(_sync_dependency)) -> dict:
        tenant = get_current_tenant()
        user = get_current_user_id()
        return {
            "tenant": str(tenant) if tenant else None,
            "user": str(user) if user else None,
        }

    return app


def _token(tenant_id: uuid.UUID, user_id: uuid.UUID) -> str:
    return create_access_token(subject=str(user_id), role="admin", tenant_id=str(tenant_id))


def test_tenant_and_user_from_token_reach_sync_endpoint() -> None:
    tenant_id, user_id = uuid.uuid4(), uuid.uuid4()
    client = TestClient(_build_app())

    resp = client.get("/ctx", headers={"Authorization": f"Bearer {_token(tenant_id, user_id)}"})

    assert resp.status_code == 200
    assert resp.json() == {"tenant": str(tenant_id), "user": str(user_id)}


def test_token_tenant_wins_over_conflicting_header() -> None:
    """A client must not be able to switch tenants with the header."""
    tenant_id, user_id, other_tenant = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    client = TestClient(_build_app())

    resp = client.get(
        "/ctx",
        headers={
            "Authorization": f"Bearer {_token(tenant_id, user_id)}",
            "X-Tenant-ID": str(other_tenant),
        },
    )

    assert resp.json()["tenant"] == str(tenant_id)


def test_header_still_used_without_token() -> None:
    tenant_id = uuid.uuid4()
    client = TestClient(_build_app())

    resp = client.get("/ctx", headers={"X-Tenant-ID": str(tenant_id)})

    assert resp.json() == {"tenant": str(tenant_id), "user": None}


def test_invalid_token_binds_nothing() -> None:
    client = TestClient(_build_app())

    resp = client.get("/ctx", headers={"Authorization": "Bearer not-a-real-token"})

    assert resp.json() == {"tenant": None, "user": None}


def test_context_does_not_leak_after_request() -> None:
    token = set_current_tenant(None)
    try:
        client = TestClient(_build_app())
        client.get("/ctx", headers={"Authorization": f"Bearer {_token(uuid.uuid4(), uuid.uuid4())}"})
        assert get_current_tenant() is None
    finally:
        reset_current_tenant(token)
