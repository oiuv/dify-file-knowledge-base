import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def valid_knowledge_id(value: str) -> str:
    if not re.fullmatch(r"[\w][\w.-]{0,127}", value, flags=re.UNICODE):
        raise ValueError(
            "knowledge_id must be 1-128 letters, digits, underscores, dots or hyphens; no paths"
        )
    return value


def child_path(root: Path, name: str) -> Path:
    root = root.resolve()
    target = (root / name).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError("Path must stay inside its configured directory")
    return target


@dataclass(frozen=True)
class Settings:
    knowledge_dir: Path = ROOT / "knowledge_base"
    data_dir: Path = ROOT / "data"
    dify_api_key: str = field(default="", repr=False)
    model_api_key: str = field(default="", repr=False)
    embedding_model: str = "qwen3.7-text-embedding-flash"
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_dimensions: int = 0
    embedding_batch_size: int = 10
    query_expansion_enabled: bool = False
    query_expansion_model: str = "qwen3.7-flash"
    query_expansion_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    rerank_enabled: bool = True
    rerank_model: str = "qwen3.7-text-rerank"
    rerank_api_url: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )
    rerank_batch_size: int = 4
    rerank_max_batch_chars: int = 80000
    rerank_api_format: str = "dashscope"
    recall_top_k: int = 20
    bm25_enabled: bool = True
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    bm25_title_weight: float = 2.0
    rrf_k: int = 60
    hybrid_top_k: int = 40
    max_document_bytes: int = 65536
    max_document_chars: int = 20000
    oversized_document_policy: str = "split"
    max_source_bytes: int = 2097152
    max_query_chars: int = 2000
    request_timeout: float = 60.0
    max_retries: int = 2
    cache_size: int = 8
    host: str = "0.0.0.0"
    port: int = 8080

    @classmethod
    def from_env(cls):
        load_dotenv(ROOT / ".env", override=False)
        defaults = cls()
        values = {}
        for name in cls.__dataclass_fields__:
            env_name = {
                "knowledge_dir": "KNOWLEDGE_BASE_DIR",
                "model_api_key": "DASHSCOPE_API_KEY",
            }.get(name, name.upper())
            raw = os.getenv(env_name)
            if raw is None:
                continue
            raw = raw.strip()
            default = getattr(defaults, name)
            if isinstance(default, bool):
                if raw.lower() not in {"true", "false", "1", "0"}:
                    raise ValueError(f"{env_name} must be true or false")
                values[name] = raw.lower() in {"true", "1"}
            elif isinstance(default, int):
                values[name] = int(raw)
            elif isinstance(default, float):
                values[name] = float(raw)
            elif isinstance(default, Path):
                values[name] = (ROOT / raw).resolve()
            else:
                values[name] = raw.strip()
        result = cls(**values)
        for name in (
            "embedding_batch_size",
            "rerank_batch_size",
            "rerank_max_batch_chars",
            "recall_top_k",
            "rrf_k",
            "hybrid_top_k",
            "max_document_bytes",
            "max_document_chars",
            "max_source_bytes",
            "max_query_chars",
            "request_timeout",
            "cache_size",
            "port",
        ):
            if getattr(result, name) <= 0:
                raise ValueError(f"{name.upper()} must be positive")
        if not math.isfinite(result.bm25_k1) or result.bm25_k1 <= 0:
            raise ValueError("BM25_K1 must be finite and positive")
        if not math.isfinite(result.bm25_b) or not 0 <= result.bm25_b <= 1:
            raise ValueError("BM25_B must be between 0 and 1")
        if not math.isfinite(result.bm25_title_weight) or result.bm25_title_weight < 0:
            raise ValueError("BM25_TITLE_WEIGHT must be finite and nonnegative")
        if result.oversized_document_policy not in {"split", "reject"}:
            raise ValueError("OVERSIZED_DOCUMENT_POLICY must be split or reject")
        if result.max_retries < 0 or result.embedding_dimensions < 0:
            raise ValueError("MAX_RETRIES and EMBEDDING_DIMENSIONS must be nonnegative")
        if result.rerank_api_format not in {"dashscope", "compatible"}:
            raise ValueError("RERANK_API_FORMAT must be dashscope or compatible")
        if not math.isfinite(result.request_timeout):
            raise ValueError("REQUEST_TIMEOUT must be finite")
        if result.port > 65535:
            raise ValueError("PORT must not exceed 65535")
        for name in ("embedding_base_url", "rerank_api_url", "query_expansion_base_url"):
            parsed = urlparse(getattr(result, name))
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError(f"{name.upper()} must be an HTTP(S) URL")
        for name in ("embedding_model", "rerank_model", "query_expansion_model"):
            if not getattr(result, name):
                raise ValueError(f"{name.upper()} must not be empty")
        return result

    @property
    def embedding_fingerprint(self):
        # Changing vector space or input formatting invalidates every stored vector.
        spec = [
            2,
            self.embedding_model,
            self.embedding_base_url.rstrip("/"),
            self.embedding_dimensions,
        ]
        return hashlib.sha256(json.dumps(spec).encode()).hexdigest()
