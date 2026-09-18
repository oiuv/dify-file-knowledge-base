import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import yaml

from .settings import Settings, child_path, valid_knowledge_id
from .splitting import split_oversized_text


@dataclass(frozen=True)
class Document:
    path: str
    content: str
    title: str
    metadata: dict
    embedding_hash: str
    embedding_text: str


def json_value(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Metadata keys must be strings")
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_value(item) for item in value]
    return value


def load_rules(kb_path: Path):
    config_path = child_path(kb_path, "kb_config.json")
    if not config_path.exists():
        return {}
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or not isinstance(config.get("metadata_rules", {}), dict):
        raise ValueError("kb_config.json must contain an object named metadata_rules")
    rules = config.get("metadata_rules", {})
    for name, rule in rules.items():
        if not isinstance(rule, dict) or rule.get("source") not in {
            "path_part",
            "frontmatter",
            "file_name",
        }:
            raise ValueError(f"Unsupported metadata rule: {name}")
        if rule["source"] == "path_part" and (
            type(rule.get("index", 0)) is not int or rule.get("index", 0) < 0
        ):
            raise ValueError(f"Invalid path index: {name}")
        if rule["source"] == "frontmatter" and not isinstance(rule.get("key"), str):
            raise ValueError(f"Missing frontmatter key: {name}")
    return rules


def parse_document(path: Path, kb_path: Path, rules: dict, settings: Settings):
    relative = path.relative_to(kb_path).as_posix()
    if not path.resolve().is_relative_to(kb_path):
        raise ValueError("Document symlink points outside the knowledge base")
    # The original file has a separate hard cap even when fallback splitting is enabled.
    source_limit = settings.max_source_bytes
    if settings.oversized_document_policy == "reject":
        source_limit = min(source_limit, settings.max_document_bytes)
    with path.open("rb") as handle:
        raw = handle.read(source_limit + 1)
    if len(raw) > settings.max_source_bytes:
        raise ValueError(
            f"exceeds MAX_SOURCE_BYTES={settings.max_source_bytes}; reduce the source file or raise this explicit hard cap"
        )
    if settings.oversized_document_policy == "reject" and len(raw) > settings.max_document_bytes:
        raise ValueError(
            f"exceeds MAX_DOCUMENT_BYTES={settings.max_document_bytes}; shorten this topic or choose a longer-context model and raise the limit"
        )
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    if settings.oversized_document_policy == "reject" and len(text) > settings.max_document_chars:
        raise ValueError(
            f"{len(text)} characters exceeds MAX_DOCUMENT_CHARS={settings.max_document_chars}"
        )
    frontmatter = {}
    lines = text.splitlines(keepends=True)
    if lines and lines[0].strip() == "---":
        end = next((i for i in range(1, len(lines)) if lines[i].strip() in {"---", "..."}), None)
        if end is None:
            raise ValueError("Unclosed YAML frontmatter")
        frontmatter = yaml.safe_load("".join(lines[1:end])) or {}
        if not isinstance(frontmatter, dict):
            raise ValueError("YAML frontmatter must be an object")
        text = "".join(lines[end + 1 :])
    content = text.strip()
    if not content:
        return []
    metadata = json_value(frontmatter)
    folders = Path(relative).parts[:-1]
    if folders:
        metadata.setdefault("category", folders[0])
    for name, rule in rules.items():
        if rule["source"] == "path_part":
            index = rule.get("index", 0)
            metadata[name] = folders[index] if index < len(folders) else None
        elif rule["source"] == "frontmatter":
            metadata[name] = json_value(frontmatter.get(rule["key"]))
        else:
            metadata[name] = path.stem
    heading = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
    title = next(
        (
            item.strip()
            for item in (
                metadata.get("topic"),
                metadata.get("title"),
                heading.group(1) if heading else None,
                path.stem,
            )
            if isinstance(item, str) and item.strip()
        ),
        path.stem,
    )
    metadata["topic"] = title
    metadata["path"] = relative

    def make_record(record_id, body, record_metadata):
        embedding_text = embedding_prefix(title, record_metadata) + body
        digest = hashlib.sha256(
            (settings.embedding_fingerprint + "\n" + embedding_text).encode()
        ).hexdigest()
        return Document(record_id, body, title, record_metadata, digest, embedding_text)

    whole = make_record(relative, content, metadata)
    if (
        len(whole.embedding_text) <= settings.max_document_chars
        and len(whole.embedding_text.encode("utf-8")) <= settings.max_document_bytes
    ):
        return [whole]
    if settings.oversized_document_policy == "reject":
        raise ValueError(
            "Document including title and metadata exceeds MAX_DOCUMENT_CHARS or MAX_DOCUMENT_BYTES"
        )
    # Reserve enough digits for any possible part count under the source byte cap.
    reserved = dict(
        metadata, chunk_index=settings.max_source_bytes, chunk_count=settings.max_source_bytes
    )
    prefix = embedding_prefix(title, reserved)
    pieces = split_oversized_text(
        content,
        settings.max_document_chars - len(prefix),
        settings.max_document_bytes - len(prefix.encode("utf-8")),
    )
    return [
        make_record(
            f"{relative}#chunk={index:06d}",
            piece,
            dict(metadata, chunk_index=index, chunk_count=len(pieces)),
        )
        for index, piece in enumerate(pieces, start=1)
    ]


def embedding_prefix(title, metadata):
    metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return f"Title: {title}\nMetadata: {metadata_json}\n\n"


def document_stats(documents):
    sources = {doc.metadata["path"] for doc in documents}
    splits = {
        doc.metadata["path"]: doc.metadata["chunk_count"]
        for doc in documents
        if doc.path != doc.metadata["path"]
    }
    return {
        "source_files": len(sources),
        "records": len(documents),
        "split_files": len(splits),
        "splits": [{"path": path, "chunks": count} for path, count in sorted(splits.items())],
    }


def scan_documents(settings: Settings, knowledge_id: str):
    kb_path = child_path(settings.knowledge_dir, valid_knowledge_id(knowledge_id))
    if not kb_path.is_dir():
        raise ValueError(f"Knowledge directory does not exist: {knowledge_id}")
    rules = load_rules(kb_path)
    documents, errors, empty = [], [], 0
    for path in sorted(kb_path.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".mdx", ".txt"}:
            continue
        try:
            records = parse_document(path, kb_path, rules, settings)
            if not records:
                empty += 1
            else:
                documents.extend(records)
        except (ValueError, OSError, yaml.YAMLError, RecursionError) as exc:
            errors.append(f"{path.relative_to(kb_path).as_posix()}: {exc}")
    if errors:
        raise ValueError("Document validation failed (nothing published):\n" + "\n".join(errors))
    return documents, empty
