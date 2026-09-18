import logging

import numpy as np

from .documents import document_stats, scan_documents
from .storage import Repository, normalize_vectors

logger = logging.getLogger(__name__)


def build_index(settings, knowledge_id, provider, rebuild=False):
    documents, empty = scan_documents(settings, knowledge_id)
    repository = Repository(settings)
    previous = repository.load(knowledge_id) if repository.path(knowledge_id).exists() else None
    old = (
        {
            doc.path: (doc, vector)
            for doc, vector in zip(previous.documents, previous.vectors, strict=True)
        }
        if previous
        else {}
    )
    vectors = [None] * len(documents)
    pending = []
    for i, document in enumerate(documents):
        cached = old.get(document.path)
        if (
            not rebuild
            and previous
            and previous.fingerprint == settings.embedding_fingerprint
            and cached
            and cached[0].embedding_hash == document.embedding_hash
        ):
            vectors[i] = cached[1]
        else:
            pending.append(i)
    deleted = len(set(old) - {doc.path for doc in documents})
    summary = {
        "knowledge_id": knowledge_id,
        **document_stats(documents),
        "documents": len(documents),
        "embedded": len(pending),
        "reused": len(documents) - len(pending),
        "removed": deleted,
        "empty_files": empty,
    }
    if (
        previous
        and not pending
        and not deleted
        and previous.fingerprint == settings.embedding_fingerprint
        and not rebuild
    ):
        return summary
    for start in range(0, len(pending), settings.embedding_batch_size):
        positions = pending[start : start + settings.embedding_batch_size]
        logger.info(
            "Embedding records %s-%s/%s for %s",
            start + 1,
            start + len(positions),
            len(pending),
            knowledge_id,
        )
        batch = normalize_vectors(
            provider.embed([documents[i].embedding_text for i in positions]), len(positions)
        )
        if settings.embedding_dimensions and batch.shape[1] != settings.embedding_dimensions:
            raise ValueError("Model returned a different EMBEDDING_DIMENSIONS")
        for position, vector in zip(positions, batch, strict=True):
            vectors[position] = vector
    if vectors:
        try:
            matrix = normalize_vectors(vectors, len(documents))
        except ValueError as exc:
            raise ValueError(
                "Embedding dimensions changed; use --rebuild to regenerate every document"
            ) from exc
    else:
        matrix = np.empty((0, settings.embedding_dimensions or 0), dtype=np.float32)
    repository.publish(knowledge_id, documents, matrix, previous.revision if previous else None)
    return summary
