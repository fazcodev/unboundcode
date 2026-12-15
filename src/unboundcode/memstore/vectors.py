"""Float32 embeddings, exact KNN, and the epoch-keyed matrix cache.

Vectors are ordinary rows in ``memory_embedding``; no native extension and no
separate vector database. The production embedder is the bundled INT8 ONNX
``BAAI/bge-small-en-v1.5`` model. A deterministic hashing embedder remains as
an explicit FTS-only fallback for a degraded install.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import struct
import threading
from pathlib import Path
from typing import Any, Iterable, Sequence

from unboundcode.memstore.store import MemoryStoreV3

try:  # numpy is a required dependency, but FTS-only remains importable
    import numpy as _np
    from numpy.typing import NDArray

except ImportError:  # pragma: no cover - pruned/degraded installs
    _np = None
    NDArray = Any  # type: ignore[misc,assignment]

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_DIM = 384
HASH_MODEL = "unboundcode-hash-256"
HASH_DIM = 256
BUNDLED_MODEL = "BAAI/bge-small-en-v1.5"
# BGE v1.5 retrieval: queries (not stored passages) carry this instruction.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_CACHED_VECTORS = 200_000
MAX_VECTOR_BYTES = 4 * 1024 * 1024
MAX_MODEL_TOKENS = 512

_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-/]*")
_EDGE = re.compile(r"[\s.,;:!?()\[\]{}\"'`]+")


def _unit(values: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(value) * float(value) for value in values))
    if norm <= 1e-12:
        return [0.0] * len(values)
    return [float(value) / norm for value in values]


def encode(vector: Sequence[float]) -> bytes:
    """Encode an L2-normalized vector as little-endian float32."""

    normalized = _unit(vector)
    return struct.pack(f"<{len(normalized)}f", *normalized)


def decode(blob: bytes, dim: int) -> list[float]:
    if dim <= 0 or len(blob) != dim * 4:
        raise ValueError("embedding blob does not match its dimension")
    return list(struct.unpack(f"<{dim}f", blob))


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(float(a) * float(b) for a, b in zip(left, right))


def _bucket(token: str, dim: int, salt: str) -> tuple[int, float]:
    digest = hashlib.blake2b(
        f"{salt}\x1f{token}".encode("utf-8"), digest_size=8
    ).digest()
    value = int.from_bytes(digest, "little")
    return value % dim, 1.0 if value & (1 << 63) else -1.0


class EmbedderUnavailableError(RuntimeError):
    """The local ONNX runtime or bundled model cannot be loaded."""


class HashingEmbedder:
    """Dependency-free lexical embedder used as the degraded fallback.

    Tokens and their character trigrams are hashed into a fixed number of
    dimensions with signed buckets. It is deterministic and normalized; it is
    not a semantic replacement for the real wheel, but it exercises the same
    vector/KNN/RRF path and is a useful degraded install.
    """

    def __init__(self, *, model: str = HASH_MODEL, dim: int = HASH_DIM):
        self.model = model
        self.dim = max(32, int(dim))

    def _terms(self, text: str) -> Iterable[str]:
        for match in _TOKEN.finditer(text or ""):
            token = match.group(0).lower().strip("_-./")
            if len(token) < 2:
                continue
            yield token
            if len(token) > 3:
                for index in range(0, len(token) - 2):
                    yield f"~{token[index:index + 3]}"

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for term in self._terms(text):
            index, sign = _bucket(term, self.dim, "token")
            vector[index] += sign
            index, sign = _bucket(term, self.dim, "trigram")
            vector[index] += 0.35 * sign
        return _unit(vector)

    def embed_query(self, text: str) -> list[float]:
        return self.embed(text)


def bundled_model_dir() -> Path:
    """Return the model directory shipped inside the installed package."""

    try:
        from unboundcode.model_data import BGE_SMALL

        return Path(BGE_SMALL)
    except Exception as error:  # pragma: no cover - broken installs only
        raise EmbedderUnavailableError(
            f"bundled model data is unavailable: {error}"
        ) from error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_normalized(path: Path) -> str:
    """SHA-256 with CRLF normalized to LF (text model files only).

    A Windows checkout with core.autocrlf converts LF JSON/text files to
    CRLF, which changes their bytes and breaks the manifest hashes even
    though the content is identical. Normalizing line endings makes
    verification checkout-independent; binary files (the .onnx weights)
    are never normalized — see _verify_model_dir.
    """
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


_VERIFIED_MODELS: dict[tuple[str, int], bool] = {}
_VERIFY_LOCK = threading.Lock()


def _verify_model_dir(directory: Path) -> dict[str, Any]:
    """Verify every bundled file against the shipped SHA-256 manifest.

    Verification runs once per process and directory mtime. It catches a
    truncated wheel or a partially copied model before a vector is written.
    """

    manifest_path = directory / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest["files"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise EmbedderUnavailableError(
            f"model manifest is unavailable: {error}"
        ) from error
    if not isinstance(files, dict) or not files:
        raise EmbedderUnavailableError("model manifest has no files")
    try:
        mtime = int(directory.stat().st_mtime_ns)
    except OSError as error:
        raise EmbedderUnavailableError(
            f"model directory is unavailable: {error}"
        ) from error
    key = (str(directory.resolve()), mtime)
    with _VERIFY_LOCK:
        if _VERIFIED_MODELS.get(key):
            return manifest
        for name, expected in files.items():
            path = directory / str(name)
            if not path.is_file():
                raise EmbedderUnavailableError(f"model file is missing: {name}")
            # Binary weights are hashed byte-exact; text/JSON model files
            # tolerate checkout line-ending conversion (CRLF vs LF).
            if str(name).endswith(".onnx"):
                actual = _sha256(path)
            else:
                actual = _sha256_normalized(path)
            if actual != expected:
                raise EmbedderUnavailableError(
                    f"model file failed SHA-256: {name}"
                )
        _VERIFIED_MODELS[key] = True
    return manifest


class OnnxEmbedder:
    """Local BGE-small sentence embedder backed by onnxruntime.

    The model is the INT8 ONNX export bundled with the package. BGE uses CLS
    pooling followed by L2 normalization; the stored vectors are always
    normalized by :func:`encode` as well.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        model: str = BUNDLED_MODEL,
        max_tokens: int = MAX_MODEL_TOKENS,
    ):
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as error:  # pragma: no cover - degraded installs only
            raise EmbedderUnavailableError(
                "onnxruntime, tokenizers, and numpy are required for local embeddings"
            ) from error

        directory = Path(model_dir) if model_dir else bundled_model_dir()
        manifest = _verify_model_dir(directory)
        self._np = np
        self._directory = directory
        self.model = str(model or manifest.get("model") or BUNDLED_MODEL)
        self.dim = int(manifest.get("dimension") or DEFAULT_DIM)
        self.max_tokens = max(8, min(int(max_tokens), MAX_MODEL_TOKENS))

        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=self.max_tokens)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Keep one process-level model quiet and deterministic; the runtime is
        # CPU-only because the model is shipped for offline use on every OS.
        options.intra_op_num_threads = 4
        self._session = ort.InferenceSession(
            str(directory / "model_int8.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {item.name for item in self._session.get_inputs()}
        output_shape = self._session.get_outputs()[0].shape
        output_dim = int(output_shape[-1]) if output_shape else self.dim
        if output_dim != self.dim:
            raise EmbedderUnavailableError(
                f"model output dimension {output_dim} does not match {self.dim}"
            )
        self._lock = threading.Lock()

    def embed(self, text: str) -> list[float]:
        encoding = self._tokenizer.encode(text or " ")
        ids = list(encoding.ids)[: self.max_tokens]
        if not ids:
            ids = [0]
        masks = list(encoding.attention_mask)[: len(ids)] or [1] * len(ids)
        types = list(encoding.type_ids)[: len(ids)] or [0] * len(ids)
        feeds: dict[str, Any] = {}
        array = self._np.asarray
        if "input_ids" in self._input_names:
            feeds["input_ids"] = array([ids], dtype=self._np.int64)
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = array([masks], dtype=self._np.int64)
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = array([types], dtype=self._np.int64)
        with self._lock:
            output = self._session.run(None, feeds)[0]
        values = self._np.asarray(output)
        if values.ndim == 3:
            vector = values[0, 0, :]
        elif values.ndim == 2:
            vector = values[0]
        else:
            raise EmbedderUnavailableError(
                "model returned an unexpected output shape"
            )
        return _unit([float(value) for value in vector.tolist()])

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query with the BGE retrieval instruction."""

        return self.embed(BGE_QUERY_PREFIX + (text or ""))


_ONNX_CACHE: dict[tuple[str, str], OnnxEmbedder] = {}
_ONNX_LOCK = threading.Lock()


def build_embedder(config: Any | None = None) -> Any | None:
    """Return the configured local embedder, or None for FTS-only retrieval.

    ``embedder: none`` and an embedder that cannot load both mean no vectors.
    The hashing embedder is never a silent fallback: its vectors are not
    semantic, and once stored they would block the real model (``upsert``
    refuses to mix models). It runs only when named explicitly as ``hash``.
    """

    name = str(getattr(config, "embedder", "") or "").strip()
    if not name or name.lower() in {"none", "off"}:
        return None
    if name.lower() in {"hash", HASH_MODEL}:
        return HashingEmbedder()

    try:
        candidate = Path(name).expanduser()
        if name in {BUNDLED_MODEL, "Xenova/bge-small-en-v1.5"}:
            directory = bundled_model_dir()
        elif candidate.is_dir():
            directory = candidate
        else:
            logger.warning("unknown embedder %s; vectors disabled, FTS-only", name)
            return None
        key = (str(directory.resolve()), name)
        with _ONNX_LOCK:
            cached = _ONNX_CACHE.get(key)
        if cached is not None:
            return cached
        minimum = int(getattr(config, "min_free_mb_vectors", 0) or 0)
        if minimum > 0:
            from unboundcode.memstore.bench import free_memory_mb

            available = free_memory_mb()
            if available is not None and available < minimum:
                logger.warning(
                    "only %.0f MiB free, below the %s MiB vector floor; "
                    "vectors disabled, FTS-only",
                    available,
                    minimum,
                )
                return None
        embedder = OnnxEmbedder(directory, model=name)
    except Exception as error:  # noqa: BLE001 - degraded install is a supported mode
        logger.warning(
            "local embedder %s could not load; vectors disabled, FTS-only: %s",
            name,
            error,
        )
        return None
    with _ONNX_LOCK:
        _ONNX_CACHE[key] = embedder
    return embedder


class VectorIndex:
    """Read/write embeddings and run exact KNN for one store."""

    def __init__(
        self,
        store: MemoryStoreV3,
        *,
        max_cached_vectors: int = MAX_CACHED_VECTORS,
    ):
        self.store = store
        self.max_cached_vectors = max(1, int(max_cached_vectors))
        self._lock = threading.RLock()
        self._cache: dict[tuple[int, str, int], tuple[list[int], Any]] = {}

    def invalidate(self) -> None:
        with self._lock:
            self._cache.clear()

    def epoch(self) -> int:
        return self.store.embed_epoch()

    def has_embeddings(self, *, model: str, dim: int) -> bool:
        row = self.store.fetchone(
            "SELECT 1 FROM memory_embedding WHERE model = ? AND dim = ? LIMIT 1",
            (model, dim),
        )
        return row is not None

    def vector_for(self, memory_id: int, *, model: str, dim: int) -> list[float] | None:
        """One stored vector for the given model, or None when it is absent."""

        row = self.store.fetchone(
            "SELECT vec FROM memory_embedding WHERE memory_id = ? AND model = ? AND dim = ?",
            (memory_id, model, dim),
        )
        if row is None:
            return None
        try:
            return decode(row["vec"], dim)
        except ValueError:
            return None

    def upsert(
        self,
        memory_id: int,
        vector: Sequence[float],
        *,
        model: str,
        dim: int,
    ) -> None:
        if len(vector) != dim:
            raise ValueError(f"embedding has {len(vector)} values, expected {dim}")
        meta_model = self.store.meta_get("embed_model", "") or ""
        try:
            meta_dim = int(self.store.meta_get("embed_dim", "0") or "0")
        except ValueError:
            meta_dim = 0
        if meta_model and meta_model != model:
            raise ValueError(
                f"memory embeddings use {meta_model}; refusing to mix {model}"
            )
        if meta_dim and meta_dim != dim:
            raise ValueError(
                f"memory embeddings use dimension {meta_dim}; refusing {dim}"
            )
        blob = encode(vector)
        if len(blob) > MAX_VECTOR_BYTES:
            raise ValueError("embedding is too large")
        with self.store.transaction():
            self.store.execute(
                """
                INSERT INTO memory_embedding (memory_id, model, dim, vec)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                  model = excluded.model,
                  dim = excluded.dim,
                  vec = excluded.vec,
                  created_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
                """,
                (memory_id, model, dim, blob),
            )
            self.store.meta_set("embed_model", model)
            self.store.meta_set("embed_dim", str(dim))
            self.store.bump_embed_epoch()
        self.invalidate()

    def delete(self, memory_id: int) -> bool:
        with self.store.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM memory_embedding WHERE memory_id = ?", (memory_id,)
            )
            removed = cursor.rowcount > 0
        if removed:
            self.store.bump_embed_epoch()
            self.invalidate()
        return removed

    def clear(self) -> None:
        """Drop vectors from a superseded model so a backfill can rebuild them."""

        with self.store.transaction():
            self.store.execute("DELETE FROM memory_embedding")
            self.store.meta_set("embed_model", "")
            self.store.meta_set("embed_dim", "")
        self.store.bump_embed_epoch()
        self.invalidate()

    def _matrix(self, *, model: str, dim: int) -> tuple[list[int], Any]:
        key = (self.epoch(), model, dim)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached
        rows = self.store.fetchall(
            "SELECT memory_id, vec FROM memory_embedding "
            "WHERE model = ? AND dim = ? ORDER BY memory_id",
            (model, dim),
        )
        ids: list[int] = []
        if _np is not None:
            vectors: list[NDArray[Any]] = []
            for row in rows:
                blob = row["vec"]
                if not isinstance(blob, (bytes, bytearray, memoryview)):
                    continue
                if len(blob) != dim * 4:
                    continue
                vector = _np.frombuffer(blob, dtype="<f4")
                if vector.shape[0] != dim:
                    continue
                ids.append(int(row["memory_id"]))
                vectors.append(vector)
            matrix: tuple[list[int], Any] = (
                ids,
                _np.vstack(vectors)
                if vectors
                else _np.empty((0, dim), dtype="<f4"),
            )
        else:  # pragma: no cover - only a pruned/degraded install
            fallback: list[list[float]] = []
            for row in rows:
                try:
                    vector = decode(row["vec"], dim)
                except ValueError:
                    continue
                ids.append(int(row["memory_id"]))
                fallback.append(vector)
            matrix = (ids, fallback)
        # A very large corpus can skip the cache; the caller still gets exact
        # KNN, and the cache remains bounded by the configured ceiling.
        if len(ids) <= self.max_cached_vectors:
            with self._lock:
                self._cache = {key: matrix}
        return matrix

    def knn(
        self,
        query: Sequence[float],
        *,
        model: str,
        dim: int,
        allowed: set[int] | None = None,
        limit: int = 30,
        min_score: float = 0.0,
    ) -> list[tuple[int, float]]:
        if len(query) != dim or limit <= 0:
            return []
        normalized = _unit(query)
        ids, vectors = self._matrix(model=model, dim=dim)
        scored: list[tuple[int, float]] = []
        if _np is not None and isinstance(vectors, _np.ndarray):
            scores = vectors @ _np.asarray(normalized, dtype="<f4")
            order = _np.argsort(scores)[::-1]
            for index in order:
                memory_id = ids[int(index)]
                if allowed is not None and memory_id not in allowed:
                    continue
                score = float(scores[int(index)])
                if score < min_score:
                    continue
                scored.append((memory_id, score))
                if len(scored) >= max(1, limit):
                    break
            return scored
        for memory_id, vector in zip(ids, vectors):
            if allowed is not None and memory_id not in allowed:
                continue
            score = dot(normalized, vector)
            if score < min_score:
                continue
            scored.append((memory_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, limit)]


__all__ = [
    "BUNDLED_MODEL",
    "DEFAULT_DIM",
    "DEFAULT_MODEL",
    "EmbedderUnavailableError",
    "HASH_DIM",
    "HASH_MODEL",
    "HashingEmbedder",
    "MAX_CACHED_VECTORS",
    "OnnxEmbedder",
    "VectorIndex",
    "build_embedder",
    "bundled_model_dir",
    "decode",
    "dot",
    "encode",
]
