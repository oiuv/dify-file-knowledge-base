"""HTTP-level contract checks against Dify's External Knowledge API specification."""

from dataclasses import replace
from typing import get_args

import pytest
from fastapi.testclient import TestClient

from knowledge_service.indexing import build_index
from knowledge_service.schemas import OPERATORS, Record
from main import create_app

HEADERS = {"Authorization": "Bearer test-secret"}
OFFICIAL_REQUEST = {
    "knowledge_id": "your-knowledge-id",
    "query": "What is Dify?",
    "retrieval_setting": {"top_k": 3, "score_threshold": 0.5},
}
OPERATOR_CASES = [
    ("contains", "text", "guide", "a.md"),
    ("not contains", "text", "other", "a.md"),
    ("start with", "text", "API", "a.md"),
    ("end with", "text", "guide", "a.md"),
    ("is", "category", "guide", "a.md"),
    ("is not", "category", "news", "a.md"),
    ("in", "category", ["guide", "reference"], "a.md"),
    ("not in", "category", ["news"], "a.md"),
    ("empty", "empty_value", None, "a.md"),
    ("not empty", "present", None, "a.md"),
    ("=", "size", 10, "a.md"),
    ("≠", "size", 20, "a.md"),
    (">", "size", 15, "b.md"),
    ("<", "size", 15, "a.md"),
    ("≥", "size", 20, "b.md"),
    ("≤", "size", 10, "a.md"),
    ("before", "released", "2026-12-01", "a.md"),
    ("after", "released", "2026-12-01", "b.md"),
]


@pytest.fixture
def contract_client(settings, provider):
    root = settings.knowledge_dir / "your-knowledge-id"
    root.mkdir()
    (root / "a.md").write_text(
        "---\ntitle: knowledge.txt\ncategory: guide\ntext: API guide\nsize: 10\n"
        "released: 2026-09-17\nempty_value: ''\npresent: value\n"
        "version: 9007199254740993\ntags: [api, dify]\n---\n"
        "This is the document for external knowledge.",
        encoding="utf-8",
    )
    (root / "b.md").write_text(
        "---\ntitle: introduce.txt\ncategory: news\ntext: other news\nsize: 20\n"
        "released: 2027-01-01\nempty_value: filled\n"
        "version: 9007199254740992\ntags: [news]\n---\n"
        "The Innovation Engine for GenAI Applications",
        encoding="utf-8",
    )
    build_index(settings, "your-knowledge-id", provider)
    with TestClient(create_app(settings, provider), raise_server_exceptions=False) as client:
        yield client


def request_with_filter(condition):
    return dict(OFFICIAL_REQUEST, metadata_condition=condition)


def test_official_example_request_and_record_schema(contract_client):
    response = contract_client.post("/retrieval", json=OFFICIAL_REQUEST, headers=HEADERS)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert set(response.json()) == {"records"}
    records = response.json()["records"]
    assert len(records) == 2
    for record in records:
        assert set(record) == {"content", "score", "title", "metadata"}
        assert isinstance(record["content"], str) and isinstance(record["title"], str)
        assert isinstance(record["metadata"], dict) and 0 <= record["score"] <= 1
    assert [record["score"] for record in records] == sorted(
        [record["score"] for record in records], reverse=True
    )
    official_record = Record.model_validate(
        {
            "content": "The Innovation Engine for GenAI Applications",
            "score": 0.66,
            "title": "introduce.txt",
            "metadata": {},
        }
    )
    assert official_record.model_dump()["metadata"] == {}


def test_operator_list_matches_official_contract():
    assert len(OPERATOR_CASES) == 18
    assert set(get_args(OPERATORS)) == {item[0] for item in OPERATOR_CASES}


@pytest.mark.parametrize("operator,name,value,expected_path", OPERATOR_CASES)
def test_all_eighteen_operators_over_http(contract_client, operator, name, value, expected_path):
    condition = {"name": name, "comparison_operator": operator}
    if value is not None:
        condition["value"] = value
    response = contract_client.post(
        "/retrieval", json=request_with_filter({"conditions": [condition]}), headers=HEADERS
    )
    assert response.status_code == 200, response.text
    assert [record["metadata"]["path"] for record in response.json()["records"]] == [expected_path]


@pytest.mark.parametrize(
    "operator,value,expected",
    [
        ("=", 9007199254740993, ["a.md"]),
        ("≠", 9007199254740993, ["b.md"]),
        (">", 9007199254740992, ["a.md"]),
        ("<", 9007199254740993, ["b.md"]),
        ("=", "9007199254740993", ["a.md"]),
        ("<", 10**400, ["a.md", "b.md"]),
    ],
)
def test_numeric_filters_preserve_large_integer_precision(
    contract_client, operator, value, expected
):
    conditions = [{"name": "version", "comparison_operator": operator, "value": value}]
    response = contract_client.post(
        "/retrieval", json=request_with_filter({"conditions": conditions}), headers=HEADERS
    )
    assert response.status_code == 200, response.text
    assert sorted(record["metadata"]["path"] for record in response.json()["records"]) == expected


def test_logical_operator_default_and_explicit_or(contract_client):
    conditions = [
        {"name": "category", "comparison_operator": "is", "value": "guide"},
        {"name": "size", "comparison_operator": ">", "value": 15},
    ]
    default = contract_client.post(
        "/retrieval", json=request_with_filter({"conditions": conditions}), headers=HEADERS
    )
    assert default.status_code == 200 and default.json() == {"records": []}
    either = contract_client.post(
        "/retrieval",
        json=request_with_filter({"logical_operator": "or", "conditions": conditions}),
        headers=HEADERS,
    )
    assert either.status_code == 200 and len(either.json()["records"]) == 2


@pytest.mark.parametrize("threshold,count", [(0, 2), (0.0, 2), (0.5, 1), (1.0, 1)])
def test_score_boundaries_and_disabled_threshold(
    contract_client, provider, monkeypatch, threshold, count
):
    monkeypatch.setattr(provider, "rerank", lambda query, documents: [(1, 0.0), (0, 1.0)])
    request = dict(OFFICIAL_REQUEST, retrieval_setting={"top_k": 3, "score_threshold": threshold})
    response = contract_client.post("/retrieval", json=request, headers=HEADERS)
    assert response.status_code == 200
    assert [record["score"] for record in response.json()["records"]] == [1.0, 0.0][:count]
    request["retrieval_setting"]["top_k"] = 1
    limited = contract_client.post("/retrieval", json=request, headers=HEADERS)
    assert limited.status_code == 200 and len(limited.json()["records"]) == 1


@pytest.mark.parametrize("threshold", [True, False, "0.5", None, -0.1, 1.1])
def test_invalid_threshold_types_and_range_are_rejected(contract_client, threshold):
    request = dict(OFFICIAL_REQUEST, retrieval_setting={"top_k": 3, "score_threshold": threshold})
    response = contract_client.post("/retrieval", json=request, headers=HEADERS)
    assert response.status_code == 422
    assert response.json()["error_code"] == 1003


@pytest.mark.parametrize(
    "field", ["knowledge_id", "query", "retrieval_setting", "top_k", "score_threshold"]
)
def test_required_fields_are_enforced(contract_client, field):
    request = dict(OFFICIAL_REQUEST, retrieval_setting=dict(OFFICIAL_REQUEST["retrieval_setting"]))
    if field in {"top_k", "score_threshold"}:
        del request["retrieval_setting"][field]
    else:
        del request[field]
    response = contract_client.post("/retrieval", json=request, headers=HEADERS)
    assert response.status_code == 422
    assert isinstance(response.json()["error_msg"], str)


def test_empty_metadata_is_an_object_over_http(contract_client, monkeypatch):
    repository = contract_client.app.state.service.repository
    snapshot = repository.load("your-knowledge-id")
    snapshot = replace(
        snapshot, documents=tuple(replace(doc, metadata={}) for doc in snapshot.documents)
    )
    monkeypatch.setattr(repository, "load", lambda knowledge_id: snapshot)
    response = contract_client.post("/retrieval", json=OFFICIAL_REQUEST, headers=HEADERS)
    assert response.status_code == 200
    assert all(record["metadata"] == {} for record in response.json()["records"])


def test_optional_metadata_and_malformed_json(contract_client):
    response = contract_client.post("/retrieval", json=request_with_filter(None), headers=HEADERS)
    assert response.status_code == 200
    invalid = contract_client.post(
        "/retrieval",
        content="{invalid",
        headers=dict(HEADERS, **{"Content-Type": "application/json"}),
    )
    assert invalid.status_code == 422
    assert isinstance(invalid.json()["error_code"], int)


def test_unexpected_failure_is_structured_non_200(contract_client, monkeypatch):
    def fail(request):
        raise RuntimeError("internal details must not escape")

    monkeypatch.setattr(contract_client.app.state.service, "retrieve", fail)
    response = contract_client.post("/retrieval", json=OFFICIAL_REQUEST, headers=HEADERS)
    assert response.status_code == 500
    assert response.json() == {
        "error_code": 5000,
        "error_msg": "Internal service error. Check server logs.",
    }
