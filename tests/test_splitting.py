from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from knowledge_service.documents import document_stats, scan_documents
from knowledge_service.indexing import build_index
from knowledge_service.splitting import split_oversized_text
from knowledge_service.storage import Repository
from main import create_app


def write(settings, content):
    path = settings.knowledge_dir / "demo" / "long.md"
    path.write_text(content, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "content,max_chars,max_bytes",
    [
        ("标题\n\n" + "中文😀正文。" * 50, 80, 100),
        ("x" * 251, 100, 1000),
        ("# Intro\n" + "a" * 80 + "\n\n## Next\n" + "b" * 80, 100, 1000),
        ("Paragraph one.\n\nParagraph two.\n\n" * 20, 80, 1000),
        ("   " * 500, 100, 100),
        ("```text\n" + "long-code-line" * 100 + "\n```", 100, 1000),
    ],
)
def test_splitter_is_lossless_and_respects_both_limits(content, max_chars, max_bytes):
    chunks = split_oversized_text(content, max_chars, max_bytes)
    assert "".join(chunks) == content
    assert all(
        chunk and len(chunk) <= max_chars and len(chunk.encode("utf-8")) <= max_bytes
        for chunk in chunks
    )
    assert split_oversized_text(content, max_chars, max_bytes) == chunks


def test_headings_preferred_and_small_code_fence_preserved():
    before = "# First\n" + "a" * 60 + "\n\n"
    after = "## Second\n" + "b" * 60
    assert split_oversized_text(before + after, 100, 1000) == [before, after]
    opening = "Intro paragraph\n\n"
    code = "```python\n# Not a heading\n\n" + "x" * 50 + "\n```\n"
    tail = "\nEnd of document " * 5
    chunks = split_oversized_text(opening + code + tail, 95, 1000)
    assert any(code in chunk for chunk in chunks)
    assert "".join(chunks) == opening + code + tail


def test_ordinary_document_is_unchanged_and_long_source_is_not_modified(settings):
    source = write(settings, "# Ordinary\n\nEntire document")
    documents, _ = scan_documents(settings, "demo")
    assert len(documents) == 1 and documents[0].path == "long.md"
    assert "chunk_index" not in documents[0].metadata
    content = "# Long topic\n\n" + "Paragraph of the same topic.\n\n" * 1800
    source.write_text(content, encoding="utf-8")
    original = source.read_bytes()
    documents, _ = scan_documents(settings, "demo")
    assert len(documents) >= 3
    assert "".join(doc.content for doc in documents) == content.strip()
    assert source.read_bytes() == original
    assert all(doc.title == "Long topic" and doc.metadata["path"] == "long.md" for doc in documents)
    assert [doc.metadata["chunk_index"] for doc in documents] == list(range(1, len(documents) + 1))
    assert all(doc.metadata["chunk_count"] == len(documents) for doc in documents)
    assert all(
        len(doc.embedding_text) <= settings.max_document_chars
        and len(doc.embedding_text.encode("utf-8")) <= settings.max_document_bytes
        for doc in documents
    )
    assert document_stats(documents)["splits"] == [{"path": "long.md", "chunks": len(documents)}]


def test_byte_only_overflow_splits_unicode_with_metadata_budget(settings):
    configured = replace(settings, max_document_chars=2000, max_document_bytes=500)
    write(settings, "---\ntitle: 多字节主题\ntags: [中文]\n---\n" + "😀你好" * 200)
    documents, _ = scan_documents(configured, "demo")
    assert len(documents) > 1
    assert "".join(doc.content for doc in documents) == "😀你好" * 200
    assert all(len(doc.embedding_text.encode("utf-8")) <= 500 for doc in documents)


def test_split_records_update_shrink_delete_and_reuse(settings, provider):
    configured = replace(settings, max_document_chars=400)
    source = write(settings, "A complete topic. " * 200)
    build_index(configured, "demo", provider)
    repository = Repository(configured)
    initial = repository.load("demo")
    assert len(initial.documents) > 1
    assert build_index(configured, "demo", provider)["embedded"] == 0
    source.write_text("Changed topic. " * 100, encoding="utf-8")
    build_index(configured, "demo", provider)
    updated = repository.load("demo")
    assert len(updated.documents) < len(initial.documents)
    assert "".join(doc.content for doc in updated.documents) == ("Changed topic. " * 100).strip()
    source.write_text("Now a short whole document", encoding="utf-8")
    build_index(configured, "demo", provider)
    current = repository.load("demo")
    assert [doc.path for doc in current.documents] == ["long.md"]
    assert "chunk_index" not in current.documents[0].metadata
    source.unlink()
    build_index(configured, "demo", provider)
    assert repository.load("demo").documents == ()


def test_changed_split_limit_cleans_old_parts_without_touching_short_docs(settings, provider):
    write(settings, "Long topic. " * 200)
    (settings.knowledge_dir / "demo" / "short.md").write_text("Short topic", encoding="utf-8")
    configured = replace(settings, max_document_chars=400)
    build_index(configured, "demo", provider)
    smaller = replace(configured, max_document_chars=300)
    summary = build_index(smaller, "demo", provider)
    assert summary["reused"] == 1
    documents, _ = scan_documents(smaller, "demo")
    snapshot = Repository(smaller).load("demo")
    assert {doc.path for doc in snapshot.documents} == {doc.path for doc in documents}


def test_source_hard_cap_and_strict_mode_preserve_published_records(settings, provider):
    source = write(settings, "Existing topic")
    build_index(settings, "demo", provider)
    repository = Repository(settings)
    revision = repository.load("demo").revision
    source.write_text("x" * 1001, encoding="utf-8")
    with pytest.raises(ValueError, match="MAX_SOURCE_BYTES"):
        build_index(replace(settings, max_source_bytes=1000), "demo", provider)
    assert repository.load("demo").revision == revision
    with pytest.raises(ValueError, match="MAX_DOCUMENT_CHARS"):
        build_index(
            replace(settings, max_document_chars=500, oversized_document_policy="reject"),
            "demo",
            provider,
        )
    assert repository.load("demo").revision == revision


def test_split_api_returns_original_source_and_segment_metadata(settings, provider):
    configured = replace(settings, max_document_chars=400)
    write(settings, "# Original title\n\n" + "Document body. " * 150)
    build_index(configured, "demo", provider)
    body = {
        "knowledge_id": "demo",
        "query": "topic",
        "retrieval_setting": {"top_k": 1, "score_threshold": 0},
        "metadata_condition": {
            "conditions": [{"name": "chunk_index", "comparison_operator": "=", "value": 2}]
        },
    }
    with TestClient(create_app(configured, provider)) as client:
        response = client.post(
            "/retrieval", json=body, headers={"Authorization": "Bearer test-secret"}
        )
        assert response.status_code == 200
        record = response.json()["records"][0]
        assert record["title"] == "Original title"
        assert record["metadata"]["path"] == "long.md"
        assert record["metadata"]["chunk_index"] == 2
        assert record["metadata"]["chunk_count"] > 1


def test_oversized_metadata_is_rejected_instead_of_silently_dropped(settings):
    write(settings, "---\ntitle: " + "t" * 1000 + "\n---\nBody")
    with pytest.raises(ValueError, match="metadata"):
        scan_documents(replace(settings, max_document_chars=500), "demo")
