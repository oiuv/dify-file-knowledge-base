import math
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from knowledge_service.indexing import build_index
from knowledge_service.lexical import BM25Index, reciprocal_rank_fusion, tokenize
from knowledge_service.schemas import RetrievalRequest
from knowledge_service.service import RetrievalService
from knowledge_service.settings import Settings
from knowledge_service.storage import Repository
from main import create_app


def request(query="catch_tell", top_k=1, threshold=0, metadata_condition=None):
    return RetrievalRequest(
        knowledge_id="demo",
        query=query,
        retrieval_setting={"top_k": top_k, "score_threshold": threshold},
        metadata_condition=metadata_condition,
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("catch_tell", {"catch_tell", "catch", "tell"}),
        ("INTERACTIVE_CATCH_TELL", {"interactive_catch_tell", "interactive", "catch", "tell"}),
        ("HTTPServerURL", {"httpserverurl", "http", "server", "url"}),
        (r"knowledge\_id", {"knowledge_id", "knowledge", "id"}),
        ("配置数据库", {"配", "置", "数", "据", "库", "配置", "置数", "数据", "据库"}),
        ("ＡＰＩ 配置", {"api", "配", "置", "配置"}),
    ],
)
def test_identifier_and_chinese_tokenization(text, expected):
    assert set(tokenize(text)) == expected


def test_bm25_reference_formula_and_repeated_query_terms():
    index = BM25Index(["", ""], ["apple apple", "banana"], title_weight=0)
    expected = math.log(2) * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 2 / 1.5))
    assert index.body.score({"apple"})[0] == pytest.approx(expected)
    assert index.rank("apple", [0, 1], 20) == [0]
    assert index.rank("apple apple apple", [0, 1], 20) == [0]
    assert index.rank("never_present", [0, 1], 20) == []
    assert index.rank("!!!", [0, 1], 20) == []


def test_title_weight_and_filtering_before_top_k():
    titles = ["catch_tell", "Other topic"]
    bodies = ["Catch user output. " * 100, "catch_tell"]
    title_index = BM25Index(titles, bodies, title_weight=2)
    assert title_index.rank("catch_tell", [0, 1], 1) == [0]
    assert title_index.rank("catch_tell", [1], 1) == [1]
    assert BM25Index(titles, bodies, title_weight=0).rank("catch_tell", [0, 1], 1) == [1]


def test_chinese_and_mixed_language_recall():
    index = BM25Index(
        ["数据库配置", "图像生成", "socket_create"],
        ["修改数据库连接参数", "绘制一张照片", "创建网络连接"],
    )
    assert index.rank("如何配置数据库", [0, 1, 2], 1) == [0]
    assert index.rank("socket_create 如何创建连接", [0, 1, 2], 1) == [2]
    assert index.rank("database", [], 1) == []
    assert BM25Index([], []).rank("query", [], 20) == []


def test_rrf_union_order_deduplication_and_score_normalization():
    fused = reciprocal_rank_fusion([[0, 1], [1, 2]])
    assert [index for index, _ in fused] == [1, 0, 2]
    assert fused[0][1] == pytest.approx((1 / 62 + 1 / 61) / (2 / 61))
    assert fused[1][1] == 0.5
    assert all(0 <= score <= 1 for _, score in fused)
    assert reciprocal_rank_fusion([[0, 0], [0]]) == [(0, 1.0)]
    assert reciprocal_rank_fusion([[2], []]) == [(2, 0.5)]
    assert reciprocal_rank_fusion([[], []]) == []


def make_complementary_corpus(settings, provider, monkeypatch):
    root = settings.knowledge_dir / "demo"
    (root / "a.md").write_text(
        "---\ncategory: other\n---\n# General output\nA vaguely relevant result", encoding="utf-8"
    )
    (root / "b.md").write_text(
        "---\ncategory: exact\n---\n# catch_tell\nThe exact function documentation",
        encoding="utf-8",
    )
    (root / "c.md").write_text("# unrelated\nUnrelated document", encoding="utf-8")

    def embed(texts):
        return [
            [0.0, 1.0]
            if "Title: catch_tell" in text
            else [-1.0, 0.0]
            if "Title: unrelated" in text
            else [1.0, 0.0]
            for text in texts
        ]

    def rerank(query, documents):
        provider.reranked.extend(documents)
        return [
            (i, 0.99 if "exact function" in document else 0.1)
            for i, document in enumerate(documents)
        ]

    monkeypatch.setattr(provider, "embed", embed)
    monkeypatch.setattr(provider, "rerank", rerank)
    build_index(settings, "demo", provider)


def test_hybrid_recovers_a_document_missed_by_vector_recall(settings, provider, monkeypatch):
    make_complementary_corpus(settings, provider, monkeypatch)
    configured = replace(settings, recall_top_k=1, hybrid_top_k=2)
    vector = RetrievalService(replace(configured, bm25_enabled=False), provider).retrieve(request())
    assert vector.records[0].metadata["path"] == "a.md"
    provider.reranked.clear()
    hybrid = RetrievalService(configured, provider).retrieve(request())
    assert hybrid.records[0].metadata["path"] == "b.md"
    assert hybrid.records[0].score == 0.99
    assert len(provider.reranked) == 2
    assert len(set(provider.reranked)) == 2


def test_metadata_filter_applies_to_both_routes(settings, provider, monkeypatch):
    make_complementary_corpus(settings, provider, monkeypatch)
    configured = replace(settings, recall_top_k=1, hybrid_top_k=2)
    condition = {
        "conditions": [{"name": "category", "comparison_operator": "is", "value": "other"}]
    }
    service = RetrievalService(configured, provider)
    provider.reranked.clear()
    result = service.retrieve(request(metadata_condition=condition))
    assert result.records[0].metadata["path"] == "a.md"
    assert len(provider.reranked) == 1 and "exact function" not in provider.reranked[0]


def test_disabled_rerank_uses_rrf_but_vector_mode_preserves_cosine(settings, provider, monkeypatch):
    make_complementary_corpus(settings, provider, monkeypatch)
    configured = replace(settings, recall_top_k=1, hybrid_top_k=2, rerank_enabled=False)
    hybrid = RetrievalService(configured, provider)
    result = hybrid.retrieve(request())
    assert result.records[0].score == 0.5
    assert hybrid.retrieve(request(threshold=0.51)).records == []
    vector = RetrievalService(replace(configured, bm25_enabled=False), provider).retrieve(request())
    assert vector.records[0].score == 1.0


def test_keyword_cache_refreshes_on_edit_shrink_delete_and_noop(settings, provider):
    source = settings.knowledge_dir / "demo" / "a.md"
    source.write_text("# alphanonce\nInitial body", encoding="utf-8")
    build_index(settings, "demo", provider)
    repository = Repository(settings)
    first = repository.load("demo")
    assert first.lexical_index.rank("alphanonce", [0], 1) == [0]
    assert repository.load("demo").lexical_index is first.lexical_index
    build_index(settings, "demo", provider)
    assert repository.load("demo").lexical_index is first.lexical_index
    source.write_text("# betamarker\nDifferent body", encoding="utf-8")
    build_index(settings, "demo", provider)
    second = repository.load("demo")
    assert second.lexical_index is not first.lexical_index
    assert second.lexical_index.rank("alphanonce", [0], 1) == []
    assert second.lexical_index.rank("betamarker", [0], 1) == [0]
    source.unlink()
    build_index(settings, "demo", provider)
    assert repository.load("demo").lexical_index.rank("betamarker", [], 1) == []


def test_hybrid_setting_changes_do_not_reembed_documents(settings, provider):
    (settings.knowledge_dir / "demo" / "a.md").write_text("# Topic\nBody", encoding="utf-8")
    build_index(settings, "demo", provider)
    changed = replace(settings, bm25_title_weight=5, rrf_k=30)
    assert changed.embedding_fingerprint == settings.embedding_fingerprint
    assert build_index(changed, "demo", provider)["embedded"] == 0
    assert Repository(replace(settings, bm25_enabled=False)).load("demo").lexical_index is None


def test_no_lexical_hits_falls_back_to_vector_candidates(settings, provider, monkeypatch):
    make_complementary_corpus(settings, provider, monkeypatch)
    service = RetrievalService(replace(settings, recall_top_k=1, hybrid_top_k=2), provider)
    provider.reranked.clear()
    result = service.retrieve(request(query="zzzznomatchzzzz"))
    assert result.records[0].metadata["path"] == "a.md"
    assert len(provider.reranked) == 1


def test_query_expansion_does_not_add_extra_rrf_votes(settings, provider, monkeypatch):
    make_complementary_corpus(settings, provider, monkeypatch)
    service = RetrievalService(
        replace(settings, query_expansion_enabled=True, recall_top_k=1), provider
    )
    provider.expansions = ["synonym one", "synonym two", "synonym three"]
    lexical = service.repository.load("demo").lexical_index
    queries = []
    original_rank = lexical.rank

    def track(query, eligible, limit):
        queries.append(query)
        return original_rank(query, eligible, limit)

    monkeypatch.setattr(lexical, "rank", track)
    service.retrieve(request())
    assert queries == ["catch_tell"]


def test_hybrid_api_preserves_dify_fields_threshold_and_top_k(settings, provider, monkeypatch):
    make_complementary_corpus(settings, provider, monkeypatch)
    with TestClient(create_app(replace(settings, recall_top_k=1), provider)) as client:
        response = client.post(
            "/retrieval",
            json=request(threshold=0.5).model_dump(),
            headers={"Authorization": "Bearer test-secret"},
        )
    assert response.status_code == 200
    records = response.json()["records"]
    assert len(records) == 1 and records[0]["metadata"]["path"] == "b.md"
    assert set(records[0]) == {"content", "score", "title", "metadata"}
    assert records[0]["score"] == 0.99


@pytest.mark.parametrize(
    "name,value",
    [
        ("BM25_K1", "0"),
        ("BM25_K1", "nan"),
        ("BM25_B", "1.1"),
        ("BM25_B", "-0.1"),
        ("BM25_TITLE_WEIGHT", "-1"),
        ("BM25_TITLE_WEIGHT", "inf"),
        ("RRF_K", "0"),
        ("HYBRID_TOP_K", "0"),
    ],
)
def test_invalid_hybrid_settings(monkeypatch, name, value):
    monkeypatch.setattr("knowledge_service.settings.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        Settings.from_env()


def test_exact_identifier_outranks_shared_component():
    index = BM25Index(["UniqueAlpha", "UniqueBeta"], ["Description", "Description"])
    assert index.rank("UniqueAlpha", [0, 1], 2) == [0, 1]


def test_fusion_candidate_limit_and_requested_top_k(settings, provider, monkeypatch):
    root = settings.knowledge_dir / "demo"
    for index in range(6):
        (root / f"{index}.md").write_text(f"# keyword {index}\nBody {index}", encoding="utf-8")
    build_index(settings, "demo", provider)
    service = RetrievalService(replace(settings, recall_top_k=3, hybrid_top_k=2), provider)
    snapshot = service.repository.load("demo")

    # Supply a deterministic lexical ranking to exercise the fusion cutoff.
    def lexical_rank(query, eligible, limit):
        return list(reversed(eligible))[:limit]

    monkeypatch.setattr(snapshot.lexical_index, "rank", lexical_rank)
    provider.reranked.clear()
    service.retrieve(request(query="keyword", top_k=1))
    assert len(provider.reranked) == 2
    provider.reranked.clear()
    response = service.retrieve(request(query="keyword", top_k=5))
    assert len(provider.reranked) == 5 and len(response.records) == 5


def test_bm25_cache_drops_stale_split_records(settings, provider):
    configured = replace(settings, max_document_chars=400)
    source = configured.knowledge_dir / "demo" / "a.md"
    source.write_text("# longidentifier\n" + "Content sentence. " * 200, encoding="utf-8")
    build_index(configured, "demo", provider)
    repository = Repository(configured)
    before = repository.load("demo")
    assert len(before.documents) > 1
    assert len(
        before.lexical_index.rank("longidentifier", list(range(len(before.documents))), 100)
    ) == len(before.documents)
    source.write_text("# shortidentifier\nShort body", encoding="utf-8")
    build_index(configured, "demo", provider)
    after = repository.load("demo")
    assert len(after.documents) == 1
    assert after.lexical_index.rank("longidentifier", [0], 100) == []
    assert after.lexical_index.rank("shortidentifier", [0], 100) == [0]
