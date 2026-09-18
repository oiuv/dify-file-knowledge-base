import json
import sqlite3
import uuid
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass
from threading import RLock

import numpy as np

from .errors import ServiceError
from .lexical import BM25Index
from .settings import Settings, child_path, valid_knowledge_id

SCHEMA_VERSION = 2


@dataclass(frozen=True)
class StoredDocument:
    path: str
    content: str
    title: str
    metadata: dict
    embedding_hash: str


@dataclass(frozen=True)
class Snapshot:
    revision: str
    fingerprint: str
    documents: tuple[StoredDocument, ...]
    vectors: np.ndarray
    lexical_index: BM25Index | None = None


def normalize_vectors(vectors, expected_count=None):
    matrix = np.asarray(vectors, dtype=np.float32)
    if (
        matrix.ndim != 2
        or matrix.shape[1] == 0
        or (expected_count is not None and len(matrix) != expected_count)
    ):
        raise ValueError("Invalid embedding count or dimensions")
    if not np.isfinite(matrix).all():
        raise ValueError("Embedding contains non-finite values")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Embedding contains a zero vector")
    return (matrix / norms).astype(np.float32)


class Repository:
    """One SQLite transaction publishes text, metadata and vectors together."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._cache = OrderedDict()
        self._lock = RLock()

    def path(self, knowledge_id):
        return child_path(self.settings.data_dir, valid_knowledge_id(knowledge_id) + ".sqlite3")

    def load(self, knowledge_id) -> Snapshot:
        path = self.path(knowledge_id)
        if not path.is_file():
            legacy = child_path(self.settings.data_dir, knowledge_id + "_meta.db")
            if legacy.exists():
                raise ServiceError(
                    503,
                    2002,
                    f"Legacy index requires rebuilding: python generate_index.py {knowledge_id}",
                )
            raise ServiceError(404, 2001, f"Knowledge base '{knowledge_id}' does not exist.")
        with self._lock:
            try:
                with closing(
                    sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)
                ) as conn:
                    conn.execute("BEGIN")
                    state = conn.execute(
                        "SELECT revision, fingerprint, dimension, schema_version FROM state WHERE id=1"
                    ).fetchone()
                    if state is None or state[3] != SCHEMA_VERSION:
                        raise ValueError("Unsupported index schema; rebuild the index")
                    revision, fingerprint, dimension, _ = state
                    cached = self._cache.get(knowledge_id)
                    if cached is not None and cached.revision == revision:
                        self._cache.move_to_end(knowledge_id)
                        return cached
                    rows = conn.execute(
                        "SELECT path, content, title, metadata, embedding_hash, vector FROM documents ORDER BY path"
                    ).fetchall()
                documents = tuple(
                    StoredDocument(*row[:3], json.loads(row[3]), row[4]) for row in rows
                )
                if any(not isinstance(doc.metadata, dict) for doc in documents):
                    raise ValueError("Stored metadata must be an object")
                vectors = (
                    np.vstack([np.frombuffer(row[5], dtype="<f4") for row in rows])
                    if rows
                    else np.empty((0, dimension), dtype=np.float32)
                )
                if vectors.shape != (len(documents), dimension) or not np.isfinite(vectors).all():
                    raise ValueError("Stored vector dimensions are inconsistent")
                vectors.setflags(write=False)
                lexical_index = (
                    BM25Index(
                        [doc.title for doc in documents],
                        [doc.content for doc in documents],
                        k1=self.settings.bm25_k1,
                        b=self.settings.bm25_b,
                        title_weight=self.settings.bm25_title_weight,
                    )
                    if self.settings.bm25_enabled
                    else None
                )
                result = Snapshot(revision, fingerprint, documents, vectors, lexical_index)
                self._cache[knowledge_id] = result
                while len(self._cache) > self.settings.cache_size:
                    self._cache.popitem(last=False)
                return result
            except (sqlite3.Error, ValueError, TypeError) as exc:
                raise ServiceError(
                    503,
                    2002,
                    "Knowledge index is unavailable or invalid; rebuild it with generate_index.py.",
                ) from exc

    def publish(self, knowledge_id, documents, vectors, expected_revision):
        path = self.path(knowledge_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        dimension = vectors.shape[1]
        with closing(sqlite3.connect(path, timeout=30)) as conn:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK(id=1), revision TEXT NOT NULL, fingerprint TEXT NOT NULL, dimension INTEGER NOT NULL, schema_version INTEGER NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS documents (path TEXT PRIMARY KEY, content TEXT NOT NULL, title TEXT NOT NULL, metadata TEXT NOT NULL, embedding_hash TEXT NOT NULL, vector BLOB NOT NULL)"
                )
                state = conn.execute("SELECT revision FROM state WHERE id=1").fetchone()
                if (state[0] if state else None) != expected_revision:
                    raise ValueError(
                        "Another index build finished concurrently; run this build again"
                    )
                conn.execute("DELETE FROM documents")
                conn.executemany(
                    "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        (
                            doc.path,
                            doc.content,
                            doc.title,
                            json.dumps(doc.metadata, ensure_ascii=False, allow_nan=False),
                            doc.embedding_hash,
                            np.asarray(vector, dtype="<f4").tobytes(),
                        )
                        for doc, vector in zip(documents, vectors, strict=True)
                    ],
                )
                conn.execute(
                    "INSERT OR REPLACE INTO state VALUES (1, ?, ?, ?, ?)",
                    (
                        uuid.uuid4().hex,
                        self.settings.embedding_fingerprint,
                        dimension,
                        SCHEMA_VERSION,
                    ),
                )
