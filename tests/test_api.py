from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from knowledge_service.errors import ProviderError
from knowledge_service.indexing import build_index
from main import create_app


def body(**changes):
    result = {
        "knowledge_id": "demo",
        "query": "guide",
        "retrieval_setting": {"top_k": 3, "score_threshold": 0.0},
    }
    result.update(changes)
    return result


@pytest.fixture
def client(settings, provider):
    root = settings.knowledge_dir / "demo"
    (root / "guide.md").write_text(
        "---\ntitle: Guide\ncategory: special\n---\n# Guide\n\nComplete body", encoding="utf-8"
    )
    (root / "other.md").write_text("Another document", encoding="utf-8")
    build_index(settings, "demo", provider)
    with TestClient(create_app(settings, provider)) as test_client:
        yield test_client


def test_api_contract_and_ordering(client):
    response = client.post(
        "/retrieval", json=body(), headers={"Authorization": "Bearer test-secret"}
    )
    assert response.status_code == 200
    records = response.json()["records"]
    assert len(records) == 2
    assert [record["score"] for record in records] == sorted(
        [record["score"] for record in records], reverse=True
    )
    assert all(
        set(record) == {"content", "score", "title", "metadata"}
        and isinstance(record["metadata"], dict)
        for record in records
    )
    assert (
        next(record for record in records if record["title"] == "Guide")["content"]
        == "# Guide\n\nComplete body"
    )
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize(
    "authorization,status,code",
    [(None, 401, 1001), ("Basic nope", 401, 1001), ("Bearer wrong", 403, 1002)],
)
def test_authentication(client, authorization, status, code):
    response = client.post(
        "/retrieval", json=body(), headers={"Authorization": authorization} if authorization else {}
    )
    assert response.status_code == status
    assert response.json()["error_code"] == code


def test_filters_threshold_and_no_match(client):
    condition = {
        "conditions": [{"name": "category", "comparison_operator": "is", "value": "special"}]
    }
    response = client.post(
        "/retrieval",
        json=body(metadata_condition=condition),
        headers={"Authorization": "Bearer test-secret"},
    )
    assert [record["title"] for record in response.json()["records"]] == ["Guide"]
    condition["conditions"][0]["value"] = "absent"
    assert client.post(
        "/retrieval",
        json=body(metadata_condition=condition),
        headers={"Authorization": "Bearer test-secret"},
    ).json() == {"records": []}
    assert client.post(
        "/retrieval",
        json=body(retrieval_setting={"top_k": 3, "score_threshold": 1.0}),
        headers={"Authorization": "Bearer test-secret"},
    ).json() == {"records": []}


@pytest.mark.parametrize(
    "changes",
    [
        {"knowledge_id": "../outside"},
        {"query": " "},
        {"retrieval_setting": {"top_k": -1, "score_threshold": 0}},
        {"retrieval_setting": {"top_k": True, "score_threshold": 0}},
        {"retrieval_setting": {"top_k": 1, "score_threshold": 1.1}},
        {
            "metadata_condition": {
                "conditions": [{"name": "x", "comparison_operator": "in", "value": "string"}]
            }
        },
    ],
)
def test_validation(client, changes):
    response = client.post(
        "/retrieval", json=body(**changes), headers={"Authorization": "Bearer test-secret"}
    )
    assert response.status_code == 422
    assert response.json()["error_code"] == 1003


def test_missing_and_legacy_knowledge_base(client, settings):
    response = client.post(
        "/retrieval",
        json=body(knowledge_id="missing"),
        headers={"Authorization": "Bearer test-secret"},
    )
    assert response.status_code == 404 and response.json()["error_code"] == 2001
    (settings.data_dir / "legacy_meta.db").write_bytes(b"preserved old index")
    response = client.post(
        "/retrieval",
        json=body(knowledge_id="legacy"),
        headers={"Authorization": "Bearer test-secret"},
    )
    assert response.status_code == 503 and "generate_index.py" in response.json()["error_msg"]


def test_model_failure_is_not_empty_success(client, provider):
    provider.failure = ProviderError()
    response = client.post(
        "/retrieval", json=body(), headers={"Authorization": "Bearer test-secret"}
    )
    assert response.status_code == 502
    assert response.json()["error_code"] == 3001


def test_model_mismatch_requires_reindex(settings, provider):
    (settings.knowledge_dir / "demo" / "a.md").write_text("Document", encoding="utf-8")
    build_index(settings, "demo", provider)
    with TestClient(create_app(replace(settings, embedding_model="different"), provider)) as client:
        response = client.post(
            "/retrieval", json=body(), headers={"Authorization": "Bearer test-secret"}
        )
    assert response.status_code == 503


def test_filter_before_recall_and_top_k_above_recall(settings, provider):
    for i in range(5):
        (settings.knowledge_dir / "demo" / f"{i}.md").write_text(
            f"---\nnumber: {i}\n---\nDocument {i}", encoding="utf-8"
        )
    build_index(settings, "demo", provider)
    with TestClient(create_app(replace(settings, recall_top_k=1), provider)) as client:
        condition = {"conditions": [{"name": "number", "comparison_operator": "=", "value": 4}]}
        response = client.post(
            "/retrieval",
            json=body(metadata_condition=condition),
            headers={"Authorization": "Bearer test-secret"},
        )
        assert response.json()["records"][0]["content"] == "Document 4"
        response = client.post(
            "/retrieval",
            json=body(retrieval_setting={"top_k": 5, "score_threshold": 0}),
            headers={"Authorization": "Bearer test-secret"},
        )
        assert len(response.json()["records"]) == 5


def test_optional_expansion_failure_and_cosine_mode(settings, provider, monkeypatch):
    (settings.knowledge_dir / "demo" / "a.md").write_text("Whole document", encoding="utf-8")
    build_index(settings, "demo", provider)

    def fail(query):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(provider, "expand", fail)
    with TestClient(
        create_app(replace(settings, query_expansion_enabled=True, rerank_enabled=False), provider)
    ) as client:
        response = client.post(
            "/retrieval", json=body(), headers={"Authorization": "Bearer test-secret"}
        )
        assert response.status_code == 200
        assert 0 <= response.json()["records"][0]["score"] <= 1
    assert provider.reranked == []
