import logging

import numpy as np

from .errors import ProviderError, ServiceError
from .lexical import reciprocal_rank_fusion
from .metadata import matches
from .schemas import Record, RetrievalResponse
from .storage import Repository, normalize_vectors

logger = logging.getLogger(__name__)


class RetrievalService:
    def __init__(self, settings, provider):
        self.settings = settings
        self.provider = provider
        self.repository = Repository(settings)

    def retrieve(self, request):
        settings = self.settings
        if len(request.query) > settings.max_query_chars:
            raise ServiceError(
                422, 1003, f"query exceeds MAX_QUERY_CHARS={settings.max_query_chars}"
            )
        snapshot = self.repository.load(request.knowledge_id)
        if snapshot.fingerprint != settings.embedding_fingerprint:
            raise ServiceError(
                503,
                2002,
                "Embedding configuration changed; rebuild this knowledge base with generate_index.py.",
            )
        # Filter before ranking so rare matching documents cannot disappear outside the recall window.
        eligible = [
            i
            for i, document in enumerate(snapshot.documents)
            if matches(document.metadata, request.metadata_condition)
        ]
        if not eligible:
            return RetrievalResponse(records=[])
        queries = [request.query]
        if settings.query_expansion_enabled:
            try:
                for item in self.provider.expand(request.query):
                    if (
                        isinstance(item, str)
                        and item.strip()
                        and len(item) <= settings.max_query_chars
                        and item not in queries
                    ):
                        queries.append(item)
                    if len(queries) == 4:
                        break
            except Exception as exc:
                logger.warning(
                    "Query expansion unavailable; using original query (%s)", type(exc).__name__
                )
        try:
            query_vectors = normalize_vectors(self.provider.embed(queries), len(queries))
        except ValueError as exc:
            raise ProviderError("Embedding service returned invalid vectors.") from exc
        if query_vectors.shape[1] != snapshot.vectors.shape[1]:
            raise ServiceError(
                503,
                2002,
                "Embedding dimensions changed; rebuild this knowledge base with --rebuild.",
            )
        similarities = snapshot.vectors[eligible] @ query_vectors.T
        recall_count = min(
            len(eligible), max(settings.recall_top_k, request.retrieval_setting.top_k)
        )
        # Recall from each query, union, then bound the reranker workload globally.
        candidate_positions = set()
        for column in similarities.T:
            candidate_positions.update(np.argsort(-column, kind="stable")[:recall_count].tolist())
        candidates = sorted(
            candidate_positions,
            key=lambda i: (-float(similarities[i].max()), snapshot.documents[eligible[i]].path),
        )[:recall_count]
        vector_indices = [eligible[i] for i in candidates]
        if settings.bm25_enabled:
            # One vector route (including expansions) and one exact-query lexical route.
            lexical_indices = snapshot.lexical_index.rank(request.query, eligible, recall_count)
            fused = reciprocal_rank_fusion([vector_indices, lexical_indices], settings.rrf_k)
            fused = fused[: max(settings.hybrid_top_k, request.retrieval_setting.top_k)]
            document_indices = [index for index, _ in fused]
            fallback_ranked = [(position, score) for position, (_, score) in enumerate(fused)]
        else:
            document_indices = vector_indices
            fallback_ranked = [
                (i, float(np.clip((similarities[position].max() + 1) / 2, 0, 1)))
                for i, position in enumerate(candidates)
            ]
        if settings.rerank_enabled:
            ranked = self.provider.rerank(
                request.query, [snapshot.documents[i].content for i in document_indices]
            )
        else:
            # Hybrid uses normalized RRF; vector-only uses normalized cosine.
            ranked = fallback_ranked
        ranked = sorted(ranked, key=lambda item: (-item[1], item[0]))
        records = []
        for position, score in ranked:
            if score < request.retrieval_setting.score_threshold:
                continue
            document = snapshot.documents[document_indices[position]]
            records.append(
                Record(
                    content=document.content,
                    score=score,
                    title=document.title,
                    metadata=document.metadata,
                )
            )
            if len(records) >= request.retrieval_setting.top_k:
                break
        return RetrievalResponse(records=records)
