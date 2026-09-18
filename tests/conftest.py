import hashlib
from dataclasses import replace

import numpy as np
import pytest

from knowledge_service.settings import Settings


class FakeProvider:
    def __init__(self):
        self.embedded = []
        self.reranked = []
        self.failure = None
        self.expansions = []

    def embed(self, texts):
        if self.failure:
            raise self.failure
        self.embedded.extend(texts)
        return [
            np.frombuffer(hashlib.sha256(text.encode()).digest(), dtype=np.uint8).astype(float) + 1
            for text in texts
        ]

    def expand(self, query):
        return self.expansions

    def rerank(self, query, documents):
        if self.failure:
            raise self.failure
        self.reranked.extend(documents)
        return [(i, max(0, 0.95 - i * 0.1)) for i in reversed(range(len(documents)))]


@pytest.fixture
def settings(tmp_path):
    config = replace(
        Settings(),
        knowledge_dir=tmp_path / "knowledge_base",
        data_dir=tmp_path / "data",
        dify_api_key="test-secret",
        model_api_key="test-model-key",
    )
    (config.knowledge_dir / "demo").mkdir(parents=True)
    return config


@pytest.fixture
def provider():
    return FakeProvider()
