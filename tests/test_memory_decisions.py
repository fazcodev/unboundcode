"""Regression tests for the memory issues found on 2026-12-05 (M21-M30).

Each test reproduces one flaw from the code reading before it asserts the fix:
pending facts missing from decision neighbours, UPDATE and SUPERSEDE being
indistinguishable, a proposal linked to a merged fact, a confirmation skipping
replacements, the reranker truncating results, the near-duplicate scan walking
every live fact, and a NOOP dropping its session evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fixtures.git_repo import GIT, run_git
from tests.fixtures.git_repo import init_repo as init_git
from unboundcode.config import MemoryConfig
from unboundcode.memstore import MemoryService, extract, repo, rerank
from unboundcode.memstore.extract import Candidate
from unboundcode.memstore.util import content_hash


@pytest.fixture
def config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(
        db_path=tmp_path / "memory_decisions.db",
        storage="hybrid",
        embedder="none",
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    (path / "src").mkdir(parents=True)
    (path / "src" / "checks.py").write_text("CHECKS = []\n", encoding="utf-8")
    return path


@pytest.fixture
def service(config: MemoryConfig, project: Path):
    instance = MemoryService(config, project_path=project, worktree_path=project)
    yield instance
    instance.close()


def _candidate(content: str, *, subject: str) -> Candidate:
    return Candidate(type="gotcha", scope="project", subject=subject, content=content)


# ── M21: decisions must see pending facts ───────────────────────────────


def test_decision_neighbours_include_a_pending_fact(service: MemoryService) -> None:
    service.save(
        "The native extension needs --forked so the test suite can isolate it.",
        type="gotcha",
        subject="test suite",
        sources=["src/checks.py"],
        storage="user",
        status="pending",
        session_id="session-1",
    )
    candidate = _candidate(
        "Run the tests with --forked because the native extension needs isolation.",
        subject="test suite",
    )

    # The old path used service.search, which never returns pending facts.
    assert service.search("--forked") == []
    neighbours = service.decision_neighbours(candidate, k=3)
    assert len(neighbours) == 1
    assert neighbours[0].status == "pending"


def test_global_candidate_never_targets_a_project_fact(tmp_path: Path) -> None:
    config = MemoryConfig(
        db_path=tmp_path / "memory_global_scope.db",
        storage="hybrid",
        embedder="hash",
    )
    project = tmp_path / "global-scope"
    project.mkdir()
    service = MemoryService(config, project_path=project, worktree_path=project)
    try:
        service.save(
            "Use the dark theme by default in this project.",
            type="preference",
            scope="project",
            subject="theme",
        )
        candidate = Candidate(
            type="preference",
            scope="global",
            subject="theme",
            content="Use the dark theme by default in this project.",
        )

        # The FTS pool scoped a global candidate to globals, but the vector
        # pool still searched the current project, so the model could be shown
        # (and later retire) a project fact from a global candidate.
        assert service.decision_neighbours(candidate) == []
    finally:
        service.close()


def test_global_candidate_keeps_its_pool_when_global_recall_is_off(
    tmp_path: Path,
) -> None:
    config = MemoryConfig(
        db_path=tmp_path / "memory_global_off.db",
        storage="hybrid",
        embedder="none",
        include_global=False,
    )
    project = tmp_path / "global-off"
    project.mkdir()
    service = MemoryService(config, project_path=project, worktree_path=project)
    try:
        existing = service.save(
            "Always use the dark theme.",
            type="preference",
            scope="global",
            subject="theme",
        )
        candidate = Candidate(
            type="preference",
            scope="global",
            subject="theme",
            content="Always use the dark theme.",
        )

        # ``include_global`` controls project recall; a global candidate still
        # needs global neighbours or it can never see its own duplicate.
        neighbours = service.decision_neighbours(candidate)
        assert [fact.id for fact in neighbours] == [existing.fact.id]
    finally:
        service.close()


def test_noop_restatement_makes_a_pending_fact_promotable(
    service: MemoryService,
) -> None:
    saved = service.save(
        "The native extension needs --forked so the test suite can isolate it.",
        type="gotcha",
        subject="test suite",
        sources=["src/checks.py"],
        storage="user",
        status="pending",
        session_id="session-1",
    )
    candidate = _candidate(
        "Run the tests with --forked because the native extension needs isolation.",
        subject="test suite",
    )

    kept = extract.save_candidates(
        service,
        [candidate],
        session_id="session-2",
        decisions={
            0: {
                "action": "NOOP",
                "target_id": saved.fact.id,
                "confidence": 0.9,
            }
        },
    )

    assert kept == []
    events = service.store.events(saved.fact.id, limit=10)
    assert any(
        event["event"] == "merged" and event["session_id"] == "session-2"
        for event in events
    )
    # Promotion counts distinct session ids, so the restatement is evidence.
    assert saved.fact.id in extract.promote_pending(service)


def test_parsed_noop_keeps_its_target_and_never_drops_the_candidate() -> None:
    items = [{"index": 0, "neighbours": [{"id": 7}, {"id": 8}]}]

    def parse(decision: dict[str, object]) -> object:
        return extract._parse_decisions(
            json.dumps({"decisions": [decision]}), items
        )

    # The parser used to discard the target, so the real decision path could
    # never record a NOOP's evidence (M30).
    assert parse({"index": 0, "action": "NOOP", "target_id": 8, "confidence": 0.9}) == {
        0: {"action": "NOOP", "target_id": 8, "confidence": 0.9}
    }
    # A target must still be one the model was shown.
    assert parse({"index": 0, "action": "NOOP", "target_id": 99, "confidence": 0.9}) is None
    # No target means no evidence can be kept, so the candidate stays as an ADD.
    assert parse({"index": 0, "action": "NOOP", "confidence": 0.9}) == {
        0: {"action": "ADD", "target_id": None, "confidence": 0.9}
    }


def test_pending_facts_are_embedded_but_never_recalled(tmp_path: Path) -> None:
    config = MemoryConfig(
        db_path=tmp_path / "memory_vectors.db",
        storage="hybrid",
        embedder="hash",
    )
    project = tmp_path / "vectors"
    project.mkdir()
    service = MemoryService(config, project_path=project, worktree_path=project)
    try:
        saved = service.save(
            "The release script tags the wheel after the tests pass.",
            subject="release",
            storage="user",
            status="pending",
        )
        row = service.store.fetchone(
            "SELECT 1 FROM memory_embedding WHERE memory_id = ?",
            (saved.fact.id,),
        )
        assert row is not None
        assert service.search("wheel tags") == []
    finally:
        service.close()


# ── M23/M25: activation applies replacements ────────────────────────────


def test_update_carries_sources_and_records_updated(service: MemoryService) -> None:
    target = service.save(
        "Use the old spinner for progress.",
        type="convention",
        subject="progress",
        predicate="renderer",
        sources=["src/checks.py"],
    )
    pending = service.save(
        "Use the new status bar as the progress renderer.",
        type="convention",
        subject="progress",
        predicate="renderer",
        storage="user",
        status="pending",
    )
    service.store.add_link(pending.fact.id, target.fact.id, "supersedes")
    service.store.add_event(
        pending.fact.id,
        "proposed",
        actor="extractor",
        data={"action": "UPDATE", "target_id": target.fact.id},
    )

    confirmed = service.confirm(pending.fact.uid)

    old = service.store.get(target.fact.id)
    assert old.status == "superseded"
    assert old.superseded_by == confirmed.id
    event_names = [event["event"] for event in service.store.events(old.id, limit=10)]
    assert "updated" in event_names
    assert "superseded" not in event_names
    assert [source.path for source in service.store.sources(confirmed.id)] == [
        "src/checks.py"
    ]


@pytest.mark.skipif(GIT is None, reason="git is required")
def test_repo_update_carries_sources_onto_the_current_index_row(
    tmp_path: Path,
) -> None:
    project = init_git(
        tmp_path / "repo",
        files={
            "src/a.py": "A = 1\n",
            "src/b.py": "B = 1\n",
            "src/c.py": "C = 1\n",
        },
    )
    config = MemoryConfig(
        db_path=tmp_path / "memory_repo_decisions.db",
        storage="repo",
        embedder="none",
    )
    instance = MemoryService(
        config, project_path=project, worktree_path=project
    )
    try:
        instance.init_repo()
        run_git(project, "add", "-A")
        run_git(project, "commit", "-q", "-m", "memory init")

        target = instance.save(
            "Use the old spinner for progress.",
            type="convention",
            subject="progress",
            predicate="renderer",
            sources=["src/a.py"],
        )
        pending = instance.save(
            "Use the new status bar as the progress renderer.",
            type="convention",
            subject="progress",
            predicate="renderer",
            sources=["src/b.py"],
            storage="user",
            status="pending",
        )
        target_two = instance.save(
            "The legacy progress view stays for compatibility.",
            type="fact",
            subject="progress legacy",
            predicate="view",
            sources=["src/c.py"],
            storage="user",
        )
        for old in (target.fact, target_two.fact):
            instance.store.add_link(pending.fact.id, old.id, "supersedes")
            instance.store.add_event(
                pending.fact.id,
                "proposed",
                data={"action": "UPDATE", "target_id": old.id},
            )

        confirmed = instance.confirm(pending.fact.uid)

        # Carrying sources rewrites the file, which re-indexes it under a new
        # row. The returned fact and every link must use that current row.
        current = instance.store.fetchone(
            "SELECT memory_id FROM repo_file WHERE uid = ?",
            (pending.fact.uid,),
        )
        assert current is not None
        assert int(current["memory_id"]) == confirmed.id
        loaded = repo.parse(
            (project / str(confirmed.repo_path)).read_bytes(),
            path=str(confirmed.repo_path),
        )
        assert loaded.sources == ["src/a.py", "src/b.py", "src/c.py"]
        assert [
            source.path for source in instance.store.sources(confirmed.id)
        ] == ["src/a.py", "src/b.py", "src/c.py"]

        for old_uid in (target.fact.uid, target_two.fact.uid):
            old = instance.get(old_uid)
            assert old.status == "superseded"
            assert old.superseded_by == confirmed.id
            events = instance.store.events(old.id, limit=10)
            updated = [
                event for event in events if event["event"] == "updated"
            ]
            assert updated and updated[0]["data"]["updated_by"] == confirmed.id
            assert all(event["event"] != "superseded" for event in events)
    finally:
        instance.close()


def test_supersede_keeps_the_superseded_event(service: MemoryService) -> None:
    target = service.save(
        "Use the old spinner for progress.",
        type="convention",
        subject="progress",
        predicate="renderer",
    )
    pending = service.save(
        "Use the new status bar as the progress renderer.",
        type="convention",
        subject="progress",
        predicate="renderer",
        storage="user",
        status="pending",
    )
    service.store.add_link(pending.fact.id, target.fact.id, "supersedes")
    service.store.add_event(
        pending.fact.id,
        "proposed",
        actor="extractor",
        data={"action": "SUPERSEDE", "target_id": target.fact.id},
    )

    service.confirm(pending.fact.uid)

    event_names = [
        event["event"]
        for event in service.store.events(target.fact.id, limit=10)
    ]
    assert "superseded" in event_names
    assert "updated" not in event_names


def test_unapplied_proposal_cannot_override_the_applied_action(
    service: MemoryService,
) -> None:
    target = service.save(
        "Use the old spinner for progress.",
        type="convention",
        subject="progress",
        predicate="renderer",
    )
    pending = service.save(
        "Use the new status bar as the progress renderer.",
        type="convention",
        subject="progress",
        predicate="renderer",
        storage="user",
        status="pending",
    )
    service.store.add_link(pending.fact.id, target.fact.id, "supersedes")
    service.store.add_event(
        pending.fact.id,
        "proposed",
        data={"action": "UPDATE", "target_id": target.fact.id},
    )
    # M24 writes this shape when a candidate merged instead of creating a row.
    service.store.add_event(
        pending.fact.id,
        "proposed",
        data={
            "action": "SUPERSEDE",
            "target_id": target.fact.id,
            "applied": False,
        },
    )

    service.confirm(pending.fact.uid)

    event_names = [
        event["event"] for event in service.store.events(target.fact.id, limit=10)
    ]
    assert "updated" in event_names
    assert "superseded" not in event_names


def test_confirm_in_user_storage_supersedes_the_same_key(
    service: MemoryService,
) -> None:
    active = service.save(
        "Run the checks with pytest.",
        type="convention",
        subject="checks",
        predicate="runner",
    )
    pending = service.save(
        "The check suite must use pytest-xdist for parallel workers.",
        type="convention",
        subject="checks",
        predicate="runner",
        storage="user",
        status="pending",
    )
    assert service.store.get(active.fact.id).status == "active"

    service.confirm(pending.fact.uid)

    old = service.store.get(active.fact.id)
    assert old.status == "superseded"
    assert old.superseded_by == pending.fact.id


# ── M24: a proposal is only linked to a new pending row ─────────────────


def test_merged_candidate_gets_no_supersedes_link(service: MemoryService) -> None:
    existing = service.save(
        "The API uses cursor pagination.",
        type="fact",
        subject="pagination",
        predicate="style",
    )
    candidate = Candidate(
        type="fact",
        scope="project",
        subject="pagination",
        predicate="style",
        content="The API uses cursor pagination.",
    )

    saved = extract.save_candidates(
        service,
        [candidate],
        session_id="session-1",
        decisions={
            0: {
                "action": "SUPERSEDE",
                "target_id": existing.fact.id,
                "confidence": 0.9,
            }
        },
    )

    assert saved == [existing.fact.id]
    links = service.store.fetchall(
        "SELECT rel FROM memory_link WHERE source_id = ? OR target_id = ?",
        (existing.fact.id, existing.fact.id),
    )
    assert links == []
    events = service.store.events(existing.fact.id, limit=10)
    proposed = [event for event in events if event["event"] == "proposed"]
    assert proposed and proposed[0]["data"]["applied"] is False


# ── M26: the reranker keeps the caller's limit ──────────────────────────


class _PassageScore:
    def score(self, query: str, passage: str) -> float:
        return float(passage.rsplit(" ", 1)[-1])


def _fake_hits(count: int) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            fact=SimpleNamespace(subject="topic", content=str(index)),
            rank=index + 1,
        )
        for index in range(count)
    ]


def test_rerank_reorders_the_head_and_keeps_the_tail() -> None:
    hits = _fake_hits(20)

    result = rerank.rerank(_PassageScore(), "topic", hits)

    assert len(result) == 20
    assert [hit.fact.content for hit in result[:15]] == [
        str(index) for index in range(14, -1, -1)
    ]
    assert [hit.fact.content for hit in result[15:]] == [
        str(index) for index in range(15, 20)
    ]
    assert [hit.rank for hit in result] == list(range(1, 21))


# ── M27: the near-duplicate scan is bounded ─────────────────────────────


def test_near_duplicate_pool_excludes_global_facts_for_project_saves(
    service: MemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[object] = []

    def fake_fts(*_args: object, **kwargs: object) -> list[object]:
        seen.append(kwargs.get("include_global"))
        return []

    monkeypatch.setattr(
        "unboundcode.memstore.retrieval.fts_candidates", fake_fts
    )

    service.save("The build runs on every push.", type="fact", subject="build")
    assert seen and seen[-1] is False

    seen.clear()
    service.save(
        "The build preference applies to every project.",
        type="preference",
        scope="global",
        subject="build",
    )
    assert seen and seen[-1] is True


def test_near_duplicate_is_found_past_the_old_row_cap(
    service: MemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    oldest = service.save(
        "The nightly build archives the coverage report after every merge.",
        type="fact",
        subject="nightly build",
    )
    with service.store.transaction():
        for index in range(6_000):
            content = f"Filler note {index} about component {index}."
            subject = f"component {index}"
            service.store.insert_fact(
                uid=f"filler-{index}",
                type="fact",
                scope="project",
                project_path=service.project_path,
                subject=subject,
                content=content,
                content_hash=content_hash(
                    scope="project",
                    project_path=service.project_path,
                    file_path=None,
                    type="fact",
                    subject=subject,
                    predicate=None,
                    content=content,
                ),
            )

    calls = {"count": 0}
    original = service._repo_presence_ids

    def counting() -> set[int]:
        calls["count"] += 1
        return original()

    monkeypatch.setattr(service, "_repo_presence_ids", counting)

    merged = service.save(
        "The nightly build archives the coverage report after every single merge.",
        type="fact",
        subject="nightly build",
    )

    assert merged.created is False
    assert merged.fact.id == oldest.fact.id
    assert calls["count"] == 1
