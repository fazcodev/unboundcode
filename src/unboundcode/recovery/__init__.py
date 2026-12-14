"""Checkpoint capture, manifests, journals, and transactional restore."""

from unboundcode.recovery.checkpoints import (
    BlobRef,
    CheckpointError,
    CheckpointManifest,
    CheckpointStore,
    Entry,
    RestoreResult,
    SkippedPath,
)
from unboundcode.recovery.journal import recover_startup


def __getattr__(name: str):
    # Import lazily: the recorder imports unboundcode.tools, whose checkpoint
    # tools import this package. An eager import here creates a cycle.
    if name in ("CheckpointRecorder", "CheckpointSummary"):
        from unboundcode.recovery import recorder

        return getattr(recorder, name)
    raise AttributeError(name)

__all__ = [
    "BlobRef",
    "CheckpointError",
    "CheckpointManifest",
    "CheckpointRecorder",
    "CheckpointStore",
    "CheckpointSummary",
    "Entry",
    "RestoreResult",
    "SkippedPath",
    "recover_startup",
]
