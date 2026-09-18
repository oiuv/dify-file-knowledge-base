import sqlite3
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import generate_index
from knowledge_service.indexing import build_index
from knowledge_service.settings import ROOT, Settings
from knowledge_service.storage import Repository
from main import create_app


def test_sqlite_transaction_rollback(settings, provider):
    root = settings.knowledge_dir / "demo"
    (root / "a.md").write_text("Original", encoding="utf-8")
    build_index(settings, "demo", provider)
    repository = Repository(settings)
    before = repository.load("demo")
    with sqlite3.connect(repository.path("demo")) as connection:
        connection.execute(
            "CREATE TRIGGER simulate_disk_failure BEFORE INSERT ON documents WHEN NEW.path = 'z.md' BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END"
        )
    (root / "a.md").write_text("Updated", encoding="utf-8")
    (root / "z.md").write_text("New document", encoding="utf-8")
    with pytest.raises(sqlite3.Error):
        build_index(settings, "demo", provider)
    after = Repository(settings).load("demo")
    assert after.revision == before.revision
    assert [doc.content for doc in after.documents] == ["Original"]


def test_running_service_reloads_after_update_and_deletion(settings, provider):
    source = settings.knowledge_dir / "demo" / "a.md"
    source.write_text("Original", encoding="utf-8")
    build_index(settings, "demo", provider)
    body = {
        "knowledge_id": "demo",
        "query": "topic",
        "retrieval_setting": {"top_k": 1, "score_threshold": 0},
    }
    with TestClient(create_app(settings, provider)) as client:

        def retrieve():
            response = client.post(
                "/retrieval", json=body, headers={"Authorization": "Bearer test-secret"}
            )
            assert response.status_code == 200
            return response.json()["records"]

        assert retrieve()[0]["content"] == "Original"
        source.write_text("Changed entirely", encoding="utf-8")
        build_index(settings, "demo", provider)
        assert retrieve()[0]["content"] == "Changed entirely"
        source.unlink()
        build_index(settings, "demo", provider)
        assert retrieve() == []


def test_check_command_never_initializes_provider_or_writes_index(settings, monkeypatch):
    (settings.knowledge_dir / "demo" / "a.md").write_text("Document", encoding="utf-8")
    monkeypatch.setattr(generate_index.Settings, "from_env", lambda: settings)

    def forbidden(*args, **kwargs):
        raise AssertionError("check must not initialize providers")

    monkeypatch.setattr(generate_index, "ModelProvider", forbidden)
    assert generate_index.main(["--all", "--check"]) == 0
    assert not settings.data_dir.exists()
    (settings.knowledge_dir / "demo" / "a.md").write_bytes(b"\xff")
    assert generate_index.main(["demo", "--check"]) == 1
    assert not settings.data_dir.exists()


@pytest.mark.parametrize(
    "name,value",
    [
        ("OVERSIZED_DOCUMENT_POLICY", "unknown"),
        ("MAX_SOURCE_BYTES", "0"),
        ("REQUEST_TIMEOUT", "nan"),
        ("REQUEST_TIMEOUT", "0"),
        ("PORT", "65536"),
        ("EMBEDDING_MODEL", ""),
        ("EMBEDDING_BASE_URL", "file:///tmp"),
        ("RERANK_API_FORMAT", "unknown"),
        ("QUERY_EXPANSION_ENABLED", "maybe"),
    ],
)
def test_invalid_environment_configuration(monkeypatch, name, value):
    monkeypatch.setattr("knowledge_service.settings.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        Settings.from_env()


def test_environment_models_and_project_relative_paths(monkeypatch, tmp_path):
    monkeypatch.setattr("knowledge_service.settings.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("EMBEDDING_MODEL", "new-embedding")
    monkeypatch.setenv("RERANK_MODEL", "new-rerank")
    monkeypatch.setenv("QUERY_EXPANSION_MODEL", "new-expansion")
    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", "relative-docs")
    monkeypatch.chdir(tmp_path)
    settings = Settings.from_env()
    assert (settings.embedding_model, settings.rerank_model, settings.query_expansion_model) == (
        "new-embedding",
        "new-rerank",
        "new-expansion",
    )
    assert settings.knowledge_dir == ROOT / "relative-docs"


@pytest.mark.parametrize(
    "key", ["", "your_dify_secret_key", "replace-with-your-own-long-random-secret"]
)
def test_startup_requires_real_dify_secret(settings, provider, key):
    with pytest.raises(ValueError, match="DIFY_API_KEY"):
        with TestClient(create_app(replace(settings, dify_api_key=key), provider)):
            pass
