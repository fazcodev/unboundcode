"""Checkpoint retention and blob garbage collection."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from tests.conftest import simulate_process_crash
from unboundcode.config import CheckpointConfig
from unboundcode.recovery.checkpoints import (
    BlobRef,
    CheckpointError,
    CheckpointManifest,
    CheckpointStore,
    Entry,
)
from unboundcode.recovery.recorder import CheckpointRecorder


def _manifest(
    store: CheckpointStore,
    *,
    checkpoint_id: str,
    session: str = "session",
    created_at: float | None = None,
    state: str = "closed",
    blob: BlobRef | None = None,
    uncovered: bool = False,
) -> CheckpointManifest:
    manifest = CheckpointManifest(
        id=checkpoint_id,
        state=state,
        created_at=time.time() if created_at is None else created_at,
        closed_at=time.time(),
        session_key=session,
        worktree_path=str(Path.cwd()),
        entries=(
            [Entry("a.txt", "modified", "manual", blob, blob.sha256)]
            if blob is not None
            else []
        ),
        uncovered=["browser_tool"] if uncovered else [],
    )
    store.write_manifest(manifest)
    return manifest


def test_prune_keeps_newest_and_interrupted(tmp_path: Path) -> None:
    store = CheckpointStore(
        tmp_path / "checkpoints",
        CheckpointConfig(keep_per_session=2, keep_days=3650),
    )
    now = time.time()
    _manifest(store, checkpoint_id="ckpt_20260101T000000Z_00000001", created_at=now - 300)
    _manifest(
        store,
        checkpoint_id="ckpt_20260101T000001Z_00000002",
        created_at=now - 200,
        state="interrupted",
    )
    _manifest(store, checkpoint_id="ckpt_20260101T000002Z_00000003", created_at=now - 100)
    _manifest(store, checkpoint_id="ckpt_20260101T000003Z_00000004", created_at=now)

    removed = store.prune()
    assert "ckpt_20260101T000000Z_00000001" in removed
    remaining = {item.id for item in store.list_manifests()}
    assert "ckpt_20260101T000001Z_00000002" in remaining  # interrupted is protected
    assert len(remaining) == 3


def test_prune_protects_active_journal(tmp_path: Path) -> None:
    store = CheckpointStore(
        tmp_path / "checkpoints",
        CheckpointConfig(keep_per_session=1, keep_days=3650),
    )
    old = _manifest(
        store,
        checkpoint_id="ckpt_20260101T000000Z_00000001",
        created_at=time.time() - 300,
    )
    _manifest(store, checkpoint_id="ckpt_20260101T000001Z_00000002", created_at=time.time())
    journal = store.journal_dir / "restore_test.json"
    journal.write_text(
        '{"state":"prepared","savepoint_id":"%s"}' % old.id,
        encoding="utf-8",
    )

    removed = store.prune()
    assert old.id not in removed
    assert store.load_manifest(old.id) is not None


def test_gc_removes_unreferenced_and_keeps_shared(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    shared = store.install_bytes(b"shared")
    orphan = store.install_bytes(b"orphan")
    _manifest(store, checkpoint_id="ckpt_20260101T000000Z_00000001", blob=shared)

    old = time.time() - 3600
    os.utime(store.blob_path(orphan.sha256), (old, old))
    os.utime(store.blob_path(shared.sha256), (old, old))
    removed = store.gc(force=True, grace_seconds=1)
    assert orphan.sha256 in removed
    assert shared.sha256 not in removed
    assert store.blob_path(orphan.sha256).exists() is False
    assert store.blob_path(shared.sha256).exists() is True


def test_gc_daily_guard(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    blob = store.install_bytes(b"orphan")
    old = time.time() - 3600
    os.utime(store.blob_path(blob.sha256), (old, old))
    assert store.gc(force=True, grace_seconds=1) == [blob.sha256]

    second = store.install_bytes(b"second")
    os.utime(store.blob_path(second.sha256), (old, old))
    assert store.gc(grace_seconds=1) == []
    assert store.blob_path(second.sha256).exists() is True


def test_gc_keeps_blob_pinned_by_open_batch_journal(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    blob = store.install_bytes(b"in-flight before-image")
    journal = store.journal_dir / "batch_test.jsonl"
    header = {
        "type": "header",
        "manifest": {"version": 1, "id": "ckpt_20260101T000000Z_00000001"},
    }
    entry = {
        "type": "entry",
        "entry": {
            "rel_path": "a.txt",
            "kind": "modified",
            "source": "file_tool",
            "before": blob.to_dict(),
            "after_sha256": None,
        },
    }
    journal.write_text(
        json.dumps(header) + "\n" + json.dumps(entry) + "\n",
        encoding="utf-8",
    )
    old = time.time() - 3600
    os.utime(store.blob_path(blob.sha256), (old, old))

    removed = store.gc(force=True, grace_seconds=1)

    assert blob.sha256 not in removed
    assert store.blob_path(blob.sha256).exists() is True


def test_restore_journal_pins_targets_and_source_manifests(
    tmp_path: Path,
) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    target = store.install_bytes(b"restore target")
    source = _manifest(
        store,
        checkpoint_id="ckpt_20260101T000000Z_00000009",
        blob=store.install_bytes(b"source before-image"),
    )
    journal = store.journal_dir / "restore_test.json"
    journal.write_text(
        json.dumps(
            {
                "version": 1,
                "restore_id": "restore_test",
                "state": "prepared",
                "source_ids": [source.id],
                "operations": [
                    {
                        "rel_path": "a.txt",
                        "target_sha256": target.sha256,
                        "pre_sha256": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    old = time.time() - 3600
    os.utime(store.blob_path(target.sha256), (old, old))

    assert target.sha256 not in store.gc(force=True, grace_seconds=1)
    assert store.blob_path(target.sha256).exists() is True
    assert source.id not in store.prune(keep_per_session=0)
    assert store.load_manifest(source.id) is not None


def test_recorder_rejects_checkpoint_over_quota(tmp_path: Path) -> None:
    config = CheckpointConfig(max_store_bytes=1, keep_days=3650)
    store = CheckpointStore(tmp_path / "checkpoints", config)
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "a.txt"
    target.write_text("x" * 1024, encoding="utf-8")
    recorder = CheckpointRecorder(
        store,
        worktree_path=repo,
        project_path=repo,
        config=config,
    )
    recorder.begin_turn("quota")
    recorder.begin_batch()
    recorder.capture_path(
        "a.txt",
        cwd=repo,
        policy={
            "allowed_roots": [str(repo)],
            "denied_globs": [],
            "max_file_bytes": 1024 * 1024,
        },
    )
    target.write_text("changed" * 1024, encoding="utf-8")

    with pytest.raises(CheckpointError) as error:
        recorder.end_batch()

    assert error.value.code == "CHECKPOINT_QUOTA"
    # §C9: the manifest is kept; the tool already ran, so deleting it would
    # make the completed change impossible to restore.
    assert [item.id for item in store.list_manifests()]


def test_store_recovers_open_batch_on_init(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    store = CheckpointStore(root)
    blob = store.install_bytes(b"before")
    checkpoint_id = "ckpt_20260101T000000Z_00000001"
    journal = store.journal_dir / "batch_test.jsonl"
    header = {
        "type": "header",
        "manifest": {
            "version": 1,
            "id": checkpoint_id,
            "state": "open",
            "worktree_path": str(tmp_path),
            "entries": [],
        },
    }
    entry = {
        "type": "entry",
        "entry": {
            "rel_path": "a.txt",
            "kind": "modified",
            "source": "file_tool",
            "before": blob.to_dict(),
            "after_sha256": None,
        },
    }
    journal.write_text(
        json.dumps(header) + "\n" + json.dumps(entry) + "\n",
        encoding="utf-8",
    )
    simulate_process_crash(store)

    recovered = CheckpointStore(root)
    manifest = recovered.load_manifest(checkpoint_id)

    assert manifest is not None
    assert manifest.state == "interrupted"
    assert manifest.entries[0].before is not None
    assert manifest.entries[0].before.sha256 == blob.sha256
    assert not journal.exists()


def test_prune_reclaims_garbage_before_checkpoints(tmp_path: Path) -> None:
    """§R5: unreferenced blobs are collected before any manifest is deleted."""
    store = CheckpointStore(
        tmp_path / "checkpoints",
        CheckpointConfig(
            keep_per_session=50, keep_days=3650, max_store_bytes=20_000
        ),
    )
    blob = store.install_bytes(b"referenced")
    _manifest(store, checkpoint_id="ckpt_20260101T000000Z_00000001", blob=blob)
    orphan = store.install_bytes(b"g" * 100_000)
    old = time.time() - 3600
    os.utime(store.blob_path(orphan.sha256), (old, old))
    os.utime(store.blob_path(blob.sha256), (old, old))

    # §R5: a dry run must simulate the forced GC, or it lists checkpoints the
    # real run would not need to delete.
    assert store.prune(dry_run=True) == []

    removed = store.prune()

    assert removed == []
    assert store.load_manifest("ckpt_20260101T000000Z_00000001") is not None
    assert not store.blob_path(orphan.sha256).exists()


def test_reinstall_refreshes_the_gc_grace_window(tmp_path: Path) -> None:
    """§R6: a re-used blob survives a forced GC."""
    store = CheckpointStore(tmp_path / "checkpoints")
    blob = store.install_bytes(b"same content")
    old = time.time() - 3600
    os.utime(store.blob_path(blob.sha256), (old, old))

    store.install_bytes(b"same content")
    removed = store.gc(force=True)

    assert blob.sha256 not in removed
    assert store.blob_path(blob.sha256).exists() is True


def test_zero_entry_manifests_do_not_consume_retention(tmp_path: Path) -> None:
    """§C8: a reporting-only manifest must not push out a real checkpoint."""
    store = CheckpointStore(
        tmp_path / "checkpoints",
        CheckpointConfig(keep_per_session=2, keep_days=3650),
    )
    now = time.time()
    blob = store.install_bytes(b"before")
    _manifest(
        store,
        checkpoint_id="ckpt_20260101T000000Z_00000001",
        created_at=now - 300,
        blob=blob,
    )
    _manifest(
        store,
        checkpoint_id="ckpt_20260101T000001Z_00000002",
        created_at=now - 200,
        blob=blob,
    )
    _manifest(
        store,
        checkpoint_id="ckpt_20260101T000002Z_00000003",
        created_at=now - 100,
        blob=blob,
    )
    _manifest(
        store,
        checkpoint_id="ckpt_20260101T000003Z_00000004",
        created_at=now,
        uncovered=True,
    )

    removed = store.prune()

    assert removed == ["ckpt_20260101T000000Z_00000001"]
    remaining = {item.id for item in store.list_manifests()}
    assert "ckpt_20260101T000001Z_00000002" in remaining
    assert "ckpt_20260101T000002Z_00000003" in remaining


def test_prune_keeps_checkpoints_whose_blobs_are_in_the_grace_window(
    tmp_path: Path,
) -> None:
    """§R5: deleting a manifest cannot reclaim a blob GC must keep."""
    store = CheckpointStore(
        tmp_path / "checkpoints",
        CheckpointConfig(
            keep_per_session=50, keep_days=3650, max_store_bytes=20_000
        ),
    )
    now = time.time()
    first = store.install_bytes(b"a" * 100_000)
    second = store.install_bytes(b"b" * 100_000)
    _manifest(
        store,
        checkpoint_id="ckpt_20260101T000000Z_00000001",
        created_at=now - 200,
        blob=first,
    )
    _manifest(
        store,
        checkpoint_id="ckpt_20260101T000001Z_00000002",
        created_at=now - 100,
        blob=second,
    )

    removed = store.prune()

    assert removed == []
    assert store.load_manifest("ckpt_20260101T000000Z_00000001") is not None
    assert store.load_manifest("ckpt_20260101T000001Z_00000002") is not None


def test_gc_clamps_the_grace_window_to_five_minutes(tmp_path: Path) -> None:
    """§R6: a caller cannot shorten the grace window below 300 seconds."""
    store = CheckpointStore(tmp_path / "checkpoints")
    blob = store.install_bytes(b"fresh")

    removed = store.gc(force=True, grace_seconds=0)

    assert removed == []
    assert store.blob_path(blob.sha256).exists() is True


def test_install_rewrites_a_blob_removed_before_utime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§R6: a GC race between exists() and utime() must not return a dead ref."""
    store = CheckpointStore(tmp_path / "checkpoints")
    blob = store.install_bytes(b"race")
    target = store.blob_path(blob.sha256)
    real_utime = os.utime

    def racing_utime(path, times=None):
        if Path(path) == target:
            target.unlink(missing_ok=True)
            raise FileNotFoundError(path)
        return real_utime(path, times)

    monkeypatch.setattr(
        "unboundcode.recovery.checkpoints.os.utime", racing_utime
    )
    fresh = store.install_bytes(b"race")

    assert store.read_blob(fresh) == b"race"
