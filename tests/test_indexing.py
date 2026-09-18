import json
from dataclasses import replace

import numpy as np
import pytest

from knowledge_service.errors import ProviderError
from knowledge_service.indexing import build_index
from knowledge_service.storage import Repository


def write(settings, name, content):
    path = settings.knowledge_dir / "demo" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_whole_document_and_incremental_lifecycle(settings, provider):
    body = "# Topic\n\n" + "one complete topic\n" * 500
    first = write(settings, "first.md", body)
    second = write(settings, "second.txt", "Second topic")
    assert build_index(settings, "demo", provider)["embedded"] == 2
    repository = Repository(settings)
    initial = repository.load("demo")
    assert len(initial.documents) == 2
    assert initial.documents[0].content == body.strip()
    assert len(initial.documents[0].content) > 6000
    assert build_index(settings, "demo", provider)["embedded"] == 0
    assert repository.load("demo").revision == initial.revision
    first.write_text("First changed", encoding="utf-8")
    write(settings, "third.md", "Third topic")
    updated = build_index(settings, "demo", provider)
    assert (updated["embedded"], updated["reused"]) == (2, 1)
    current = repository.load("demo")
    assert [doc.content for doc in current.documents] == [
        "First changed",
        "Second topic",
        "Third topic",
    ]
    np.testing.assert_array_equal(current.vectors[1], initial.vectors[1])
    second.unlink()
    first.write_text(" \n", encoding="utf-8")
    deleted = build_index(settings, "demo", provider)
    assert (deleted["embedded"], deleted["removed"]) == (0, 2)
    assert [doc.path for doc in repository.load("demo").documents] == ["third.md"]
    (settings.knowledge_dir / "demo" / "third.md").unlink()
    build_index(settings, "demo", provider)
    assert repository.load("demo").documents == ()


def test_configuration_and_model_changes_invalidate_vectors(settings, provider):
    write(
        settings,
        "folder/a.md",
        "---\ntitle: First\nalternative: Second\ntags: [guide, api]\nupdated: 2026-09-17\n---\nEntire body",
    )
    build_index(settings, "demo", provider)
    config = {"metadata_rules": {"topic": {"source": "frontmatter", "key": "alternative"}}}
    write(settings, "kb_config.json", json.dumps(config))
    assert build_index(settings, "demo", provider)["embedded"] == 1
    document = Repository(settings).load("demo").documents[0]
    assert document.title == "Second"
    assert document.metadata["updated"] == "2026-09-17"
    assert document.metadata["tags"] == ["guide", "api"]
    assert document.metadata["path"] == "folder/a.md"
    assert document.content == "Entire body"
    changed = replace(settings, embedding_model="next-embedding-model")
    assert build_index(changed, "demo", provider)["embedded"] == 1
    assert build_index(changed, "demo", provider, rebuild=True)["embedded"] == 1


@pytest.mark.parametrize(
    "bad_content", ["x" * 20001, "---\ntitle: unclosed", "---\n- invalid\n---\nbody"]
)
def test_bad_documents_leave_published_index_unchanged(settings, provider, bad_content):
    settings = replace(settings, oversized_document_policy="reject")
    path = write(settings, "a.md", "Original")
    build_index(settings, "demo", provider)
    repository = Repository(settings)
    revision = repository.load("demo").revision
    path.write_text(bad_content, encoding="utf-8")
    before = len(provider.embedded)
    with pytest.raises(ValueError):
        build_index(settings, "demo", provider)
    assert repository.load("demo").revision == revision
    assert len(provider.embedded) == before


def test_provider_failure_preserves_previous_index(settings, provider):
    path = write(settings, "a.md", "Original")
    build_index(settings, "demo", provider)
    previous = Repository(settings).load("demo")
    path.write_text("Changed", encoding="utf-8")
    provider.failure = ProviderError()
    with pytest.raises(ProviderError):
        build_index(settings, "demo", provider)
    assert Repository(settings).load("demo").revision == previous.revision


def test_optimistic_write_conflict(settings, provider):
    write(settings, "a.md", "Original")
    build_index(settings, "demo", provider)
    repository = Repository(settings)
    previous = repository.load("demo")
    repository.publish("demo", previous.documents, previous.vectors, previous.revision)
    with pytest.raises(ValueError, match="concurrently"):
        repository.publish("demo", previous.documents, previous.vectors, previous.revision)


def test_byte_limit_is_checked_before_decoding(settings, provider):
    write(settings, "a.md", "中" * 50)
    with pytest.raises(ValueError, match="MAX_DOCUMENT_BYTES"):
        build_index(
            replace(settings, max_document_bytes=100, oversized_document_policy="reject"),
            "demo",
            provider,
        )
    assert not provider.embedded


def test_dimension_change_requires_rebuild(settings, provider, monkeypatch):
    write(settings, "a.md", "Original")
    build_index(settings, "demo", provider)
    write(settings, "b.md", "Another")
    monkeypatch.setattr(provider, "embed", lambda texts: [[1, 2] for _ in texts])
    with pytest.raises(ValueError, match="--rebuild"):
        build_index(settings, "demo", provider)
    build_index(settings, "demo", provider, rebuild=True)
    assert Repository(settings).load("demo").vectors.shape == (2, 2)


@pytest.mark.parametrize("extension", ["mdx", "MDX"])
def test_mdx_is_indexed_as_text_with_frontmatter_and_incremental_updates(
    settings, provider, extension
):
    body = "import Tabs from '@theme/Tabs';\n\n# Build\n<Tabs>Build instructions</Tabs>"
    path = write(settings, f"build.{extension}", "---\ntitle: Build from Source\n---\n" + body)
    original = path.read_bytes()
    write(settings, "theme.ts", "export default 'not a document'")
    summary = build_index(settings, "demo", provider)
    assert summary["source_files"] == summary["embedded"] == 1
    document = Repository(settings).load("demo").documents[0]
    assert document.content == body
    assert document.title == "Build from Source"
    assert document.metadata["path"] == f"build.{extension}"
    assert path.read_bytes() == original
    assert build_index(settings, "demo", provider)["embedded"] == 0
    path.write_text("# Updated build guide", encoding="utf-8")
    assert build_index(settings, "demo", provider)["embedded"] == 1
