"""Dashboard API and auth checks against the real FastAPI app."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from unboundcode.auth.capabilities import Capability
from unboundcode.config import MemoryConfig, Settings
from unboundcode.memstore import MemoryService
from unboundcode.web import auth as web_auth
from unboundcode.web import projects as projects_api
from unboundcode.web.projects import invalidate_catalog, list_projects
from unboundcode.web.server import create_app


@pytest.fixture
def dashboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "src").mkdir()
    (project / "src" / "a.py").write_text("VALUE = 1\n", encoding="utf-8")

    config = MemoryConfig(
        db_path=tmp_path / "memory_v3.db",
        storage="hybrid",
        allow_hard_delete=False,
    )
    settings = Settings(memory=config)
    monkeypatch.setattr("unboundcode.config._settings", settings)
    monkeypatch.setattr(web_auth, "_nonce_path", tmp_path / "nonces.json")
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.config_path",
        lambda: tmp_path / "config.yaml",
    )
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.provider_ready",
        lambda provider: provider == "gemini",
    )
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.known_models", lambda provider: {"pro"}
    )
    monkeypatch.setattr("unboundcode.web.projects._registry_map", lambda: {})

    from unboundcode.sessions.manager import SessionStore

    sessions = SessionStore(tmp_path / "sessions")
    sessions.create(
        agent_id="unboundcode", session_id="s1", project_path=str(project)
    )
    sessions.create(
        agent_id="unboundcode",
        session_id="s2",
        project_path=str(project) + "/",
    )
    sessions.create(
        agent_id="unboundcode",
        session_id="s3",
        project_path=str(tmp_path / "gone"),
    )
    monkeypatch.setattr("unboundcode.web.projects.SessionStore", lambda: sessions)

    service = MemoryService(config, project_path=project, worktree_path=project)
    active = service.save(
        "Use the shared MemoryService for dashboard reads.", subject="architecture"
    )
    file_fact = service.save(
        "Keep this module importable.",
        scope="file",
        file_path="src/a.py",
        sources=["src/a.py"],
        subject="a.py",
    )
    global_fact = service.save(
        "Prefer short commit subjects.", scope="global", type="preference"
    )
    pending = service.save(
        "A pending candidate.", status="pending", subject="candidate"
    )
    service.close()
    invalidate_catalog()

    project_row = next(
        row for row in list_projects()["projects"] if row["name"] == "project"
    )

    manager = web_auth.get_session_manager()
    session = manager.create_session(
        name="dashboard-test",
        session_type="api",
        profile="developer",
        ttl_seconds=60,
    )
    # The fixture stands in for the nonce-exchanged bootstrap session.
    session.metadata["dashboard"] = True
    client = TestClient(create_app())
    client.cookies.set(web_auth.COOKIE_NAME, session.token)
    yield {
        "client": client,
        "project": project_row,
        "project_path": project,
        "sessions": sessions,
        "active": active.fact.uid,
        "file_fact": file_fact.fact.uid,
        "global": global_fact.fact.uid,
        "pending": pending.fact.uid,
        "session": session,
        "config": config,
        "settings": settings,
        "tmp_path": tmp_path,
    }
    client.close()
    invalidate_catalog()


def test_unauthenticated_memory_and_project_routes_are_401(dashboard) -> None:
    client = TestClient(create_app())
    try:
        assert client.get("/api/projects").status_code == 401
        assert (
            client.get(
                f"/api/memory/facts?project={dashboard['project']['id']}"
            ).status_code
            == 401
        )
        removed = client.post(
            "/api/memories", json={"content": "old writer"}
        )
        assert removed.status_code == 404
        assert removed.headers["content-type"].startswith("application/json")
    finally:
        client.close()


def test_project_required_for_scoped_reads(dashboard) -> None:
    for path in (
        "/api/memory/facts?scope=project",
        "/api/memory/stats",
        "/api/memory/health",
    ):
        response = dashboard["client"].get(path)
        assert response.status_code == 400, path
        assert response.json()["code"] == "PROJECT_REQUIRED", path


def test_catalog_is_deduped_and_lists_the_project(dashboard) -> None:
    response = dashboard["client"].get("/api/projects")
    assert response.status_code == 200
    payload = response.json()
    assert not payload.get("refreshing")
    ids = [row["id"] for row in payload["projects"]]
    assert ids.count(dashboard["project"]["id"]) == 1
    assert payload["projects"][0]["id"] == dashboard["project"]["id"]
    assert any(row["missing"] for row in payload["projects"])
    assert dashboard["project"]["session_count"] == 2
    assert dashboard["project"]["repo_state"] == "none"
    # Active project + file facts, never the global row.
    assert dashboard["project"]["fact_count"] == 2


def test_project_detail_is_the_only_full_path_and_marks_this_worktree(dashboard) -> None:
    response = dashboard["client"].get(
        f"/api/projects/{dashboard['project']['id']}"
    )
    assert response.status_code == 200
    detail = response.json()
    assert detail["root"] == str(dashboard["project_path"])
    assert detail["this_worktree_id"] in {
        item["id"] for item in detail["worktrees"]
    }


def test_removed_worker_worktree_maps_to_its_project(
    dashboard, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = dashboard["tmp_path"] / "worktrees" / "p_demo" / "sw_1" / "t1"
    worker.mkdir(parents=True)
    dashboard["sessions"].create(
        agent_id="unboundcode",
        session_id="worker-session",
        project_path=str(worker),
    )
    monkeypatch.setattr(
        "unboundcode.web.projects._registry_map",
        lambda: {
            os.path.normcase(os.path.realpath(str(worker))): projects_api._canonical(
                str(dashboard["project_path"])
            )
        },
    )
    invalidate_catalog()

    rows = list_projects()["projects"]
    assert not any(row["name"] == "t1" for row in rows)
    project = next(row for row in rows if row["id"] == dashboard["project"]["id"])
    assert project["session_count"] == 3


def test_canonicalization_is_shared_by_repo_subdirectories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "a").mkdir()
    (repo / "b").mkdir()
    calls: list[str] = []

    def fake_root(path):
        calls.append(str(path))
        return repo

    projects_api._canonical_cache.clear()
    monkeypatch.setattr(projects_api, "canonical_project_root", fake_root)

    assert projects_api._canonical(str(repo / "a")) == str(repo)
    assert projects_api._canonical(str(repo / "b")) == str(repo)
    assert len(calls) == 1
    projects_api._canonical_cache.clear()


def test_catalog_shortens_paths_outside_home() -> None:
    raw = "C:/ProgramData/UnboundCode" if os.name == "nt" else "/var/lib/unboundcode-test"
    short = projects_api._short_path(raw)
    assert short != raw
    assert not os.path.isabs(short)


def test_same_basename_projects_are_disambiguated(dashboard) -> None:
    sessions = dashboard["sessions"]
    roots = []
    for parent in ("alpha", "beta"):
        root = dashboard["tmp_path"] / parent / "repo"
        root.mkdir(parents=True)
        roots.append(root)
        sessions.create(
            agent_id="unboundcode",
            session_id=f"same-{parent}",
            project_path=str(root),
        )
    assert roots
    invalidate_catalog()

    names = {row["name"] for row in list_projects()["projects"]}
    assert "alpha/repo" in names
    assert "beta/repo" in names


def test_file_scope_is_under_project_and_global_is_separate(dashboard) -> None:
    project_id = dashboard["project"]["id"]
    response = dashboard["client"].get(
        f"/api/memory/facts?project={project_id}&scope=project&status=active"
    )
    assert response.status_code == 200
    subjects = {row["subject"] for row in response.json()["facts"]}
    assert {"architecture", "a.py"} <= subjects
    assert "legacy" not in subjects

    global_response = dashboard["client"].get(
        f"/api/memory/facts?project={project_id}&scope=global"
    )
    assert global_response.status_code == 200
    global_facts = global_response.json()["facts"]
    assert len(global_facts) == 1
    assert global_facts[0]["scope"] == "global"
    assert "short commit subjects" in global_facts[0]["content"]


def test_detail_confirm_archive_and_supersede(dashboard) -> None:
    client = dashboard["client"]
    project_id = dashboard["project"]["id"]
    headers = {"X-UnboundCode-Client": "dashboard"}
    active = dashboard["active"]
    pending = dashboard["pending"]

    detail = client.get(f"/api/memory/facts/{active}?project={project_id}")
    assert detail.status_code == 200
    assert detail.json()["content"].startswith("Use the shared")
    presence = detail.json()["presence_worktrees"]
    assert presence
    assert any(item["present"] for item in presence)
    assert all("path" not in item for item in presence)

    confirmed = client.post(
        f"/api/memory/facts/{pending}/confirm?project={project_id}",
        json={},
        headers=headers,
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["status"] == "active"

    archived = client.post(
        f"/api/memory/facts/{dashboard['file_fact']}/forget?project={project_id}",
        json={},
        headers=headers,
    )
    assert archived.status_code == 200
    assert archived.json()["status"] == "archived"

    replacement = client.post(
        f"/api/memory/facts/{active}/supersede?project={project_id}",
        json={"content": "Use the service for reads and writes.", "reason": "new"},
        headers=headers,
    )
    assert replacement.status_code == 200
    assert replacement.json()["uid"] != active

    # The old fact keeps a resolvable link to its replacement (one batched
    # lookup, not one query per link end).
    old_detail = client.get(f"/api/memory/facts/{active}?project={project_id}")
    assert old_detail.status_code == 200
    assert old_detail.json()["status"] == "superseded"
    assert old_detail.json()["superseded_by_uid"] == replacement.json()["uid"]
    assert any(
        link["source_uid"] == replacement.json()["uid"]
        and link["rel"] == "supersedes"
        for link in old_detail.json()["links"]
    )


def test_confirm_accepts_an_omitted_body(dashboard) -> None:
    response = dashboard["client"].post(
        f"/api/memory/facts/{dashboard['active']}/confirm?"
        f"project={dashboard['project']['id']}",
        headers={"X-UnboundCode-Client": "dashboard"},
    )
    assert response.status_code == 200
    assert response.json()["uid"] == dashboard["active"]


def test_mutations_require_the_dashboard_header(dashboard) -> None:
    response = dashboard["client"].post(
        f"/api/memory/facts/{dashboard['active']}/confirm?"
        f"project={dashboard['project']['id']}",
        json={},
    )
    assert response.status_code == 403


def test_settings_explain_why_hosted_is_unavailable(dashboard) -> None:
    payload = dashboard["client"].get("/api/memory/settings").json()
    assert payload["mode"] == "local"
    assert payload["hosted_available"] is False
    assert payload["unavailable_reason"] == "Select a hosted model first"


def test_settings_explain_missing_credentials(dashboard, monkeypatch) -> None:
    # A real fresh install has neither a model nor provider credentials; the
    # credentials are the blocker to surface first (plan 4.3 example).
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.provider_ready", lambda provider: False
    )
    payload = dashboard["client"].get("/api/memory/settings").json()
    assert payload["any_provider_ready"] is False
    assert payload["unavailable_reason"] == "No provider credentials are configured"


def test_settings_preserve_config_and_require_hosted_confirmation(
    dashboard,
) -> None:
    client = dashboard["client"]
    config_path = dashboard["tmp_path"] / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "default_provider": "gemini",
                "providers": {"gemini": {"api_key": "keep"}},
                "memory": {"engine": "v3"},
            }
        ),
        encoding="utf-8",
    )
    headers = {"X-UnboundCode-Client": "dashboard"}
    local = client.put(
        "/api/memory/settings", json={"mode": "local"}, headers=headers
    )
    assert local.status_code == 200
    assert local.json()["mode"] == "local"
    saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert saved["providers"]["gemini"]["api_key"] == "keep"

    missing_confirm = client.put(
        "/api/memory/settings",
        json={"mode": "hosted", "model": "gemini/pro"},
        headers=headers,
    )
    assert missing_confirm.status_code == 400
    assert missing_confirm.json()["code"] == "CONFIRM_REQUIRED"

    hosted = client.put(
        "/api/memory/settings",
        json={
            "mode": "hosted",
            "model": "gemini/pro",
            "confirm_hosted": True,
        },
        headers=headers,
    )
    assert hosted.status_code == 200
    assert hosted.json()["mode"] == "hosted"


def test_cursor_is_uid_based_and_does_not_duplicate_rows(dashboard) -> None:
    service = MemoryService(
        dashboard["config"],
        project_path=dashboard["project_path"],
        worktree_path=dashboard["project_path"],
    )
    try:
        for index in range(5):
            service.save(f"Cursor fact {index}", subject=f"cursor {index}")
    finally:
        service.close()

    project_id = dashboard["project"]["id"]
    first = dashboard["client"].get(
        f"/api/memory/facts?project={project_id}&scope=project&limit=2"
    )
    assert first.status_code == 200
    first_rows = first.json()["facts"]
    cursor = first.json()["next_cursor"]
    assert cursor
    payload = json.loads(base64.urlsafe_b64decode(cursor).decode())
    assert payload["id"] == first_rows[-1]["uid"]
    assert "o" not in payload

    second = dashboard["client"].get(
        f"/api/memory/facts?project={project_id}&scope=project&limit=2&cursor={cursor}"
    )
    assert second.status_code == 200
    second_rows = second.json()["facts"]
    assert {row["uid"] for row in first_rows}.isdisjoint(
        {row["uid"] for row in second_rows}
    )

    invalid = dashboard["client"].get(
        f"/api/memory/facts?project={project_id}&scope=project&cursor=not-a-cursor"
    )
    assert invalid.status_code == 400
    assert invalid.json()["code"] == "INVALID_CURSOR"


def test_fact_sources_hide_absolute_worktree_paths(dashboard) -> None:
    response = dashboard["client"].get(
        f"/api/memory/facts/{dashboard['file_fact']}?"
        f"project={dashboard['project']['id']}"
    )
    assert response.status_code == 200
    assert "worktree_path" not in response.text
    assert str(dashboard["project_path"]) not in response.text
    source = response.json()["sources"][0]
    assert source["path"] == "src/a.py"
    assert source["worktree_id"]


def test_health_has_no_absolute_checkout_paths(dashboard) -> None:
    response = dashboard["client"].get(
        f"/api/memory/health?project={dashboard['project']['id']}"
    )
    assert response.status_code == 200
    assert str(dashboard["tmp_path"]) not in response.text
    assert "project_path" not in response.json()["repo"]


def test_health_counts_every_failed_job(dashboard) -> None:
    from unboundcode.memstore.jobs import enqueue
    from unboundcode.worktrees.paths import project_id

    service = MemoryService(
        dashboard["config"],
        project_path=dashboard["project_path"],
        worktree_path=dashboard["project_path"],
    )
    try:
        pid = project_id(str(dashboard["project_path"]))
        for index in range(6):
            job_id = enqueue(
                service.store,
                "digest",
                {},
                key=f"failed:{index}",
                project_id=pid,
            )
            service.store.execute(
                "UPDATE job_queue SET status = 'failed', last_error = 'boom' "
                "WHERE id = ?",
                (job_id,),
            )
    finally:
        service.close()

    response = dashboard["client"].get(
        f"/api/memory/health?project={dashboard['project']['id']}"
    )
    assert response.status_code == 200
    assert response.json()["failed_jobs"] == 6
    assert response.json()["jobs"]["failed"] == 6


def test_sync_without_repo_memory_is_refused(dashboard) -> None:
    response = dashboard["client"].post(
        f"/api/memory/repo/sync?project={dashboard['project']['id']}",
        headers={"X-UnboundCode-Client": "dashboard"},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "SERVICE_UNAVAILABLE"


def test_sync_reports_pending_review_count(
    dashboard, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeService:
        def sync_repo(self):
            return {
                "available": True,
                "initialized": True,
                "indexed": 2,
                "unchanged": 1,
                "conflicts": [],
                "duplicates": [],
                "errors": [],
                "ok": True,
            }

        def counts(self, *, project_path):
            return {"needs_review": 4}

        def close(self):
            pass

    monkeypatch.setattr(
        "unboundcode.web.routes.memory.build_memory_service",
        lambda root: FakeService(),
    )
    response = dashboard["client"].post(
        f"/api/memory/repo/sync?project={dashboard['project']['id']}",
        headers={"X-UnboundCode-Client": "dashboard"},
    )
    assert response.status_code == 200
    assert response.json()["needs_review"] == 4

    # The documented body form works as well as the query form.
    body_response = dashboard["client"].post(
        "/api/memory/repo/sync",
        json={"project": dashboard["project"]["id"]},
        headers={"X-UnboundCode-Client": "dashboard"},
    )
    assert body_response.status_code == 200
    assert body_response.json()["needs_review"] == 4


def test_needs_review_detail_explains_why(dashboard) -> None:
    service = MemoryService(
        dashboard["config"],
        project_path=dashboard["project_path"],
        worktree_path=dashboard["project_path"],
    )
    try:
        saved = service.save(
            "A changed fact needs review.",
            subject="review-me",
            status="needs_review",
        )
    finally:
        service.close()

    response = dashboard["client"].get(
        f"/api/memory/facts/{saved.fact.uid}?project={dashboard['project']['id']}"
    )
    assert response.status_code == 200
    assert response.json()["review_reason"]


def test_stats_does_not_return_the_database_path(dashboard) -> None:
    response = dashboard["client"].get(
        f"/api/memory/stats?project={dashboard['project']['id']}"
    )
    assert response.status_code == 200
    assert "db_path" not in response.json()["index"]
    assert str(dashboard["tmp_path"]) not in response.text


def test_worktree_filter_is_applied_before_the_page_limit(dashboard) -> None:
    other = dashboard["tmp_path"] / "other-checkout"
    other.mkdir()
    service = MemoryService(
        dashboard["config"],
        project_path=dashboard["project_path"],
        worktree_path=other,
    )
    try:
        branch_only = service.save(
            "This fact belongs to another checkout.",
            subject="branch-only",
            sources=["src/a.py"],
        )
    finally:
        service.close()

    project_id = dashboard["project"]["id"]
    this_page = dashboard["client"].get(
        f"/api/memory/facts?project={project_id}&scope=project&worktree=this"
    )
    assert this_page.status_code == 200
    assert branch_only.fact.uid not in {
        row["uid"] for row in this_page.json()["facts"]
    }

    all_page = dashboard["client"].get(
        f"/api/memory/facts?project={project_id}&scope=project&worktree=all"
    )
    assert all_page.status_code == 200
    assert branch_only.fact.uid in {
        row["uid"] for row in all_page.json()["facts"]
    }


def test_unknown_worktree_id_is_rejected(dashboard) -> None:
    response = dashboard["client"].get(
        f"/api/memory/facts?project={dashboard['project']['id']}"
        "&scope=project&worktree=w_doesnotexist"
    )
    assert response.status_code == 400
    assert response.json()["code"] == "INVALID_WORKTREE"


def test_row_tags_are_capped_at_ten(dashboard) -> None:
    service = MemoryService(
        dashboard["config"],
        project_path=dashboard["project_path"],
        worktree_path=dashboard["project_path"],
    )
    try:
        fact = service.save(
            "A fact with many tags.",
            subject="tagged",
            tags=[f"tag-{index}" for index in range(15)],
        )
    finally:
        service.close()

    response = dashboard["client"].get(
        f"/api/memory/facts?project={dashboard['project']['id']}"
        "&scope=project&status=active&limit=100"
    )
    row = next(
        item for item in response.json()["facts"] if item["uid"] == fact.fact.uid
    )
    assert len(row["tags"]) == 10


def test_jobs_tick_only_wakes_a_worker(dashboard) -> None:
    response = dashboard["client"].post(
        "/api/memory/jobs/tick",
        headers={"X-UnboundCode-Client": "dashboard"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["woken"] is False
    assert body["running"] is False
    assert "owner" in body


def test_hard_delete_is_capability_and_config_gated(dashboard) -> None:
    client = dashboard["client"]
    project_id = dashboard["project"]["id"]
    headers = {"X-UnboundCode-Client": "dashboard"}
    uid = dashboard["global"]

    denied = client.delete(
        f"/api/memory/facts/{uid}?project={project_id}", headers=headers
    )
    assert denied.status_code == 403

    dashboard["session"].capabilities.grant(
        Capability.MEMORY_DELETE, granted_by="test", reason="test"
    )
    still_denied = client.delete(
        f"/api/memory/facts/{uid}?project={project_id}", headers=headers
    )
    assert still_denied.status_code == 403

    dashboard["config"].allow_hard_delete = True
    deleted = client.delete(
        f"/api/memory/facts/{uid}?project={project_id}", headers=headers
    )
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True


def test_hard_delete_refuses_another_projects_fact(dashboard, tmp_path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    service = MemoryService(
        dashboard["config"], project_path=other, worktree_path=other
    )
    try:
        saved = service.save("A fact from another project.")
    finally:
        service.close()

    dashboard["session"].capabilities.grant(
        Capability.MEMORY_DELETE, granted_by="test", reason="test"
    )
    dashboard["config"].allow_hard_delete = True
    response = dashboard["client"].delete(
        f"/api/memory/facts/{saved.fact.uid}?project={dashboard['project']['id']}",
        headers={"X-UnboundCode-Client": "dashboard"},
    )
    assert response.status_code == 404
    assert response.json()["code"] == "NOT_FOUND"


def test_hard_delete_is_cookie_only(dashboard) -> None:
    client = dashboard["client"]
    project_id = dashboard["project"]["id"]
    headers = {
        "X-UnboundCode-Client": "dashboard",
        "Authorization": f"Bearer {dashboard['session'].token}",
    }
    dashboard["session"].capabilities.grant(
        Capability.MEMORY_DELETE, granted_by="test", reason="test"
    )
    dashboard["config"].allow_hard_delete = True
    denied = client.delete(
        f"/api/memory/facts/{dashboard['global']}?project={project_id}",
        headers=headers,
    )
    assert denied.status_code == 403


def test_bootstrap_nonce_is_single_use_and_cookie_is_http_only(dashboard) -> None:
    client = TestClient(create_app())
    try:
        nonce = web_auth.mint_bootstrap_nonce()
        first = client.get(
            f"/api/auth/bootstrap?nonce={nonce}&next=/api/projects",
            follow_redirects=False,
        )
        assert first.status_code == 303
        cookie = first.headers.get("set-cookie", "")
        assert "HttpOnly" in cookie
        assert "samesite=strict" in cookie.lower()

        second = client.get(
            f"/api/auth/bootstrap?nonce={nonce}", follow_redirects=False
        )
        assert second.status_code == 401
    finally:
        client.close()


def test_host_and_unknown_api_guards(dashboard) -> None:
    client = dashboard["client"]
    foreign = client.get(
        "/api/settings", headers={"host": "attacker.example"}
    )
    assert foreign.status_code == 403
    missing = client.get("/api/does-not-exist")
    assert missing.status_code == 404
    assert missing.json()["code"] == "NOT_FOUND"


def test_catalog_defaults_to_a_missing_project_when_it_is_the_only_one(
    dashboard, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unboundcode.sessions.manager import SessionStore

    store = SessionStore(tmp_path / "missing-sessions")
    store.create(
        agent_id="unboundcode",
        session_id="gone",
        project_path=str(tmp_path / "gone-only"),
    )
    monkeypatch.setattr("unboundcode.web.projects.SessionStore", lambda: store)
    monkeypatch.setattr(
        projects_api,
        "_catalog_meta",
        lambda: {"counts": {}, "stale": set(), "last_sync": None},
    )
    invalidate_catalog()

    payload = list_projects()
    assert len(payload["projects"]) == 1
    assert payload["projects"][0]["missing"] is True
    # A missing checkout is still the only readable selection (plan 3.4).
    assert payload["default_id"] == payload["projects"][0]["id"]


def test_global_facts_are_usable_without_a_project(dashboard) -> None:
    client = dashboard["client"]
    uid = dashboard["global"]

    detail = client.get(f"/api/memory/facts/{uid}")
    assert detail.status_code == 200
    assert detail.json()["scope"] == "global"
    assert detail.json()["content"].startswith("Prefer short commit")

    # A project fact still needs its project; the server's cwd must never
    # silently stand in for one (plan 4.2).
    project_fact = client.get(f"/api/memory/facts/{dashboard['active']}")
    assert project_fact.status_code == 400
    assert project_fact.json()["code"] == "PROJECT_REQUIRED"

    archived = client.post(
        f"/api/memory/facts/{uid}/forget",
        json={},
        headers={"X-UnboundCode-Client": "dashboard"},
    )
    assert archived.status_code == 200
    assert archived.json()["status"] == "archived"


def test_invalid_scope_is_rejected(dashboard) -> None:
    response = dashboard["client"].get(
        f"/api/memory/facts?project={dashboard['project']['id']}&scope=session"
    )
    assert response.status_code == 400
    assert response.json()["code"] == "INVALID_REQUEST"


def test_fact_routes_are_scoped_to_the_selected_project(dashboard, tmp_path) -> None:
    other = tmp_path / "other-project"
    other.mkdir()
    service = MemoryService(
        dashboard["config"], project_path=other, worktree_path=other
    )
    try:
        saved = service.save("A fact that belongs to another project.", subject="other")
    finally:
        service.close()

    project_id = dashboard["project"]["id"]
    headers = {"X-UnboundCode-Client": "dashboard"}
    detail = dashboard["client"].get(
        f"/api/memory/facts/{saved.fact.uid}?project={project_id}"
    )
    assert detail.status_code == 404
    assert detail.json()["code"] == "NOT_FOUND"

    # Archive is not a way around the project boundary either.
    archived = dashboard["client"].post(
        f"/api/memory/facts/{saved.fact.uid}/forget?project={project_id}",
        json={},
        headers=headers,
    )
    assert archived.status_code == 404
    assert archived.json()["code"] == "NOT_FOUND"


def test_decision_routes_validate_and_save(dashboard, monkeypatch) -> None:
    monkeypatch.setattr(
        "unboundcode.memstore.decision_settings._key_available",
        lambda parsed: False,
    )
    monkeypatch.setattr(
        "unboundcode.memstore.decision.build_decision_client", lambda config: None
    )
    client = dashboard["client"]
    headers = {"X-UnboundCode-Client": "dashboard"}

    initial = client.get("/api/memory/decision")
    assert initial.status_code == 200, initial.text
    assert initial.json()["configured"] is False
    assert initial.json()["applies_to"] == "all_projects"

    missing = client.put(
        "/api/memory/decision",
        json={"model": "openrouter:typesafe/jev-1.14", "stages": []},
        headers=headers,
    )
    assert missing.status_code == 400
    assert missing.json()["code"] == "CONFIRM_REQUIRED"

    saved = client.put(
        "/api/memory/decision",
        json={
            "model": "openrouter:typesafe/jev-1.14",
            "stages": ["candidate", "triage"],
            "confirm_model": True,
        },
        headers=headers,
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["configured"] is True
    assert saved.json()["stages"] == ["candidate", "triage"]

    gated = client.put(
        "/api/memory/decision",
        json={
            "model": "openrouter:typesafe/jev-1.14",
            "stages": ["rerank"],
            "confirm_model": True,
        },
        headers=headers,
    )
    assert gated.status_code == 400
    assert gated.json()["code"] == "DECISION_STAGE_FORBIDDEN"

    unavailable = client.post("/api/memory/decision/test", headers=headers)
    assert unavailable.status_code == 400
    assert unavailable.json()["code"] == "DECISION_UNAVAILABLE"


def test_decision_write_requires_the_dashboard_header(dashboard) -> None:
    response = dashboard["client"].put(
        "/api/memory/decision",
        json={"model": "", "stages": []},
    )
    assert response.status_code == 403
    assert response.json()["code"] == "FORBIDDEN"


def test_search_cursor_is_score_based_and_does_not_duplicate_rows(dashboard) -> None:
    """Plan 4.4: a non-empty q paginates over FTS5 score; the cursor carries
    ``s`` and pages never repeat a row."""
    service = MemoryService(
        dashboard["config"],
        project_path=dashboard["project_path"],
        worktree_path=dashboard["project_path"],
    )
    try:
        service.save(
            "deploy deploy deploy rollback notes for the release train",
            subject="deploy notes",
        )
        service.save(
            "deploy once and mention rollback in passing",
            subject="deploy once",
        )
        service.save(
            "rollback is a deploy escape hatch worth keeping",
            subject="rollback hatch",
        )
        service.save("unrelated gardening fact", subject="gardening")
    finally:
        service.close()

    client = dashboard["client"]
    project_id = dashboard["project"]["id"]
    first = client.get(
        f"/api/memory/facts?project={project_id}&scope=project&q=deploy+rollback&limit=2"
    )
    assert first.status_code == 200, first.text
    first_rows = first.json()["facts"]
    cursor = first.json()["next_cursor"]
    assert cursor
    payload = json.loads(base64.urlsafe_b64decode(cursor).decode())
    assert payload["id"] == first_rows[-1]["uid"]
    assert "s" in payload

    second = client.get(
        f"/api/memory/facts?project={project_id}&scope=project&q=deploy+rollback"
        f"&limit=2&cursor={cursor}"
    )
    assert second.status_code == 200, second.text
    second_rows = second.json()["facts"]
    seen = {row["uid"] for row in first_rows}
    assert seen.isdisjoint({row["uid"] for row in second_rows})
    assert all(row["uid"] not in seen for row in second_rows)
    # The unrelated fact matches neither term and must not appear.
    assert all("gardening" not in row["content"] for row in first_rows + second_rows)


def test_search_cursor_mismatch_is_rejected(dashboard) -> None:
    """A scored cursor without q (or a browse cursor with q) is invalid
    rather than silently switching orderings mid-pagination."""
    client = dashboard["client"]
    project_id = dashboard["project"]["id"]

    scored = base64.urlsafe_b64encode(
        json.dumps({"u": "2026-01-01T00:00:00+00:00", "id": "x", "s": 1.5}).encode()
    ).decode()
    no_query = client.get(
        f"/api/memory/facts?project={project_id}&scope=project&cursor={scored}"
    )
    assert no_query.status_code == 400
    assert no_query.json()["code"] == "INVALID_CURSOR"

    browse = base64.urlsafe_b64encode(
        json.dumps({"u": "2026-01-01T00:00:00+00:00", "id": "x"}).encode()
    ).decode()
    with_query = client.get(
        f"/api/memory/facts?project={project_id}&scope=project&q=deploy&cursor={browse}"
    )
    assert with_query.status_code == 400
    assert with_query.json()["code"] == "INVALID_CURSOR"


def test_project_scope_filter_is_applied_before_the_page_limit(dashboard) -> None:
    """Plan 4.4: the project+file scope filter runs in SQL, so a page is
    never shortened by Python-side filtering after LIMIT."""
    service = MemoryService(
        dashboard["config"],
        project_path=dashboard["project_path"],
        worktree_path=dashboard["project_path"],
    )
    try:
        for index in range(3):
            service.save(
                f"project fact number {index}",
                subject=f"project {index}",
            )
        service.save(
            "a global fact that must not leak into the project page",
            subject="global leak",
            scope="global",
        )
    finally:
        service.close()

    client = dashboard["client"]
    project_id = dashboard["project"]["id"]
    first = client.get(
        f"/api/memory/facts?project={project_id}&scope=project&limit=2"
    )
    assert first.status_code == 200, first.text
    first_rows = first.json()["facts"]
    assert len(first_rows) == 2
    assert all(row["scope"] in ("project", "file") for row in first_rows)
    cursor = first.json()["next_cursor"]
    assert cursor

    second = client.get(
        f"/api/memory/facts?project={project_id}&scope=project&limit=2&cursor={cursor}"
    )
    assert second.status_code == 200, second.text
    second_rows = second.json()["facts"]
    seen = {row["uid"] for row in first_rows}
    assert seen.isdisjoint({row["uid"] for row in second_rows})
    assert all("global leak" not in row["content"] for row in first_rows + second_rows)


def test_stats_project_counts_include_global_facts(dashboard) -> None:
    """Plan 4.2/5.1: the "This project" counters include global facts, like
    the list does, so the cards never disagree with the rows."""
    service = MemoryService(
        dashboard["config"],
        project_path=dashboard["project_path"],
        worktree_path=dashboard["project_path"],
    )
    try:
        service.save("one project fact", subject="p1")
        service.save("one global fact", subject="g1", scope="global")
    finally:
        service.close()

    response = dashboard["client"].get(
        f"/api/memory/stats?project={dashboard['project']['id']}"
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    # The fixture seeds project and global facts too; the invariant is that
    # every global fact is counted in the project branch as well as the
    # global branch, so the cards match the list.
    assert payload["project"]["by_scope"]["global"] == payload["global"][
        "by_scope"
    ]["global"]
    assert payload["project"]["by_scope"]["global"] >= 1


def test_row_review_reason_is_present_for_needs_review_facts(dashboard) -> None:
    """Plan 5.2: the row carries the review reason (hover) without opening
    the drawer."""
    service = MemoryService(
        dashboard["config"],
        project_path=dashboard["project_path"],
        worktree_path=dashboard["project_path"],
    )
    try:
        saved = service.save(
            "a fact whose source will change",
            subject="stale soon",
            sources=["src/a.py"],
        )
        fact_id = saved.fact.id
        service.store.execute(
            "UPDATE memory SET status = 'needs_review' WHERE id = ?",
            (fact_id,),
        )
        service.store.execute(
            "INSERT INTO memory_event (memory_id, event, actor, data, created_at) "
            "VALUES (?, 'stale', 'sync', ?, '2026-01-01T00:00:00+00:00')",
            (fact_id, json.dumps({"paths": ["src/a.py"]})),
        )
    finally:
        service.close()

    response = dashboard["client"].get(
        f"/api/memory/facts?project={dashboard['project']['id']}"
        "&scope=project&status=needs_review"
    )
    assert response.status_code == 200, response.text
    rows = response.json()["facts"]
    assert len(rows) == 1
    assert rows[0]["needs_review"] is True
    assert rows[0]["review_reason"] == "Sources changed: src/a.py"
