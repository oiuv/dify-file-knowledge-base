import json
from dataclasses import replace

import httpx
import pytest
from openai import OpenAI

from knowledge_service.errors import ProviderError
from knowledge_service.provider import ModelProvider


def test_rerank_payload_batch_offsets_and_configured_model(settings):
    configured = replace(
        settings,
        rerank_model="configured-rerank",
        rerank_api_url="https://models.test/rerank",
        rerank_batch_size=2,
        rerank_max_batch_chars=30,
    )
    provider = ModelProvider(configured)
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        assert payload["model"] == "configured-rerank"
        assert request.headers["Authorization"] == "Bearer test-model-key"
        assert str(request.url) == "https://models.test/rerank"
        docs = payload["input"]["documents"]
        assert payload["parameters"]["top_n"] == len(docs)
        assert sum(len(doc) + len(payload["input"]["query"]) for doc in docs) <= 30
        calls.append(docs)
        return httpx.Response(
            200,
            json={
                "output": {
                    "results": [
                        {"index": i, "relevance_score": float(doc[-1]) / 10}
                        for i, doc in enumerate(docs)
                    ]
                }
            },
        )

    provider.http.close()
    provider.http = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        result = provider.rerank(
            "query", ["document 1", "document 2", "document 3", "document 4", "document 5"]
        )
        assert result == [(4, 0.5), (3, 0.4), (2, 0.3), (1, 0.2), (0, 0.1)]
        assert len(calls) == 3
    finally:
        provider.close()


@pytest.mark.parametrize(
    "payload",
    [
        {"output": {"results": []}},
        {"output": {"results": [{"index": 0, "relevance_score": 2}]}},
        {"output": {"results": [{"index": 99, "relevance_score": 0.8}]}},
        {"code": "bad"},
    ],
)
def test_invalid_rerank_responses_are_errors(settings, payload):
    provider = ModelProvider(settings)
    provider.http.close()
    provider.http = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    )
    try:
        with pytest.raises(ProviderError):
            provider.rerank("query", ["document"])
    finally:
        provider.close()


def test_transient_rerank_retry_and_compatible_format(settings, monkeypatch):
    provider = ModelProvider(replace(settings, rerank_api_format="compatible"))
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        assert payload["documents"] == ["document"]
        calls.append(payload)
        if len(calls) == 1:
            return httpx.Response(429)
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.8}]})

    provider.http.close()
    provider.http = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("knowledge_service.provider.time.sleep", lambda seconds: None)
    try:
        assert provider.rerank("query", ["document"]) == [(0, 0.8)]
        assert len(calls) == 2
    finally:
        provider.close()


def test_embedding_uses_env_model_dimensions_and_response_indices(settings):
    provider = ModelProvider(
        replace(settings, embedding_model="configured-embedding", embedding_dimensions=2)
    )

    def handler(request):
        payload = json.loads(request.content)
        assert payload["model"] == "configured-embedding"
        assert payload["dimensions"] == 2
        return httpx.Response(
            200,
            json={
                "data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}],
                "model": "configured-embedding",
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    provider.embedding_client.close()
    provider.embedding_client = OpenAI(
        api_key="test",
        base_url="https://models.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        assert provider.embed(["a", "b"]) == [[1, 0], [0, 1]]
    finally:
        provider.close()


def test_repeated_zero_embedding_indices_retry_individually(settings, caplog):
    provider = ModelProvider(replace(settings, embedding_dimensions=2, embedding_batch_size=2))
    calls = []
    expected = {"a": [1, 0], "b": [0, 1], "c": [1, 1], "d": [1, 2], "e": [2, 1]}

    def handler(request):
        payload = json.loads(request.content)
        texts = payload["input"]
        calls.append(texts)
        assert payload["dimensions"] == 2
        # Intentionally reverse ambiguous results: no positional guess is safe.
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": expected[t]} for t in reversed(texts)],
                "model": settings.embedding_model,
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    provider.embedding_client.close()
    provider.embedding_client = OpenAI(
        api_key="test",
        base_url="https://models.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        assert provider.embed(["a", "b", "c"]) == [expected[t] for t in ("a", "b", "c")]
        assert provider.embed(["d", "e"]) == [expected[t] for t in ("d", "e")]
        assert calls == [["a", "b"], ["a"], ["b"], ["c"], ["d"], ["e"]]
        assert caplog.text.count("Embedding endpoint repeated index=0") == 1
    finally:
        provider.close()


@pytest.mark.parametrize("indices", [[0], [0, 0, 0], [1, 1], [-1, 0], [0, 2]])
def test_other_invalid_embedding_indices_fail_without_guessing(settings, indices):
    provider = ModelProvider(settings)
    calls = []

    def handler(request):
        calls.append(json.loads(request.content)["input"])
        return httpx.Response(
            200,
            json={
                "data": [{"index": index, "embedding": [1, 0]} for index in indices],
                "model": settings.embedding_model,
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    provider.embedding_client.close()
    provider.embedding_client = OpenAI(
        api_key="test",
        base_url="https://models.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        with pytest.raises(ProviderError):
            provider.embed(["a", "b"])
        assert calls == [["a", "b"]]
    finally:
        provider.close()


def test_embedding_fallback_failure_does_not_return_partial_vectors(settings):
    provider = ModelProvider(settings)
    calls = []

    def handler(request):
        texts = json.loads(request.content)["input"]
        calls.append(texts)
        if texts == ["b"]:
            return httpx.Response(401, json={"error": {"message": "Invalid API key"}})
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [1, 0]} for _ in texts],
                "model": settings.embedding_model,
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    provider.embedding_client.close()
    provider.embedding_client = OpenAI(
        api_key="test",
        base_url="https://models.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        with pytest.raises(ProviderError):
            provider.embed(["a", "b"])
        assert calls == [["a", "b"], ["a"], ["b"]]
    finally:
        provider.close()
