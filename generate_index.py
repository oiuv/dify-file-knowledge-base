"""Index whole documents, with configurable splitting only for oversized inputs."""

import argparse
import json
import logging
import sys

from knowledge_service.documents import document_stats, scan_documents
from knowledge_service.indexing import build_index
from knowledge_service.provider import ModelProvider
from knowledge_service.settings import Settings


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a Dify knowledge base: whole documents with an oversized-input fallback"
    )
    parser.add_argument("knowledge_id", nargs="?")
    parser.add_argument(
        "--all", action="store_true", help="Process every knowledge_base subdirectory"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate documents only; no model calls or index writes",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Regenerate every vector, including unchanged documents",
    )
    args = parser.parse_args(argv)
    if bool(args.knowledge_id) == args.all:
        parser.error("Specify one knowledge_id or --all")
    if args.check and args.rebuild:
        parser.error("--check and --rebuild cannot be combined")
    settings = Settings.from_env()
    if not settings.knowledge_dir.is_dir():
        print(f"Knowledge directory does not exist: {settings.knowledge_dir}", file=sys.stderr)
        return 1
    ids = (
        sorted(
            path.name
            for path in settings.knowledge_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
        if args.all
        else [args.knowledge_id]
    )
    if not ids:
        print("No knowledge bases found", file=sys.stderr)
        return 1
    failed, provider = False, None
    try:
        for knowledge_id in ids:
            try:
                if args.check:
                    documents, empty = scan_documents(settings, knowledge_id)
                    result = {
                        "knowledge_id": knowledge_id,
                        "valid_documents": len({doc.metadata["path"] for doc in documents}),
                        **document_stats(documents),
                        "empty_files": empty,
                        "max_content_chars": max(
                            (len(doc.content) for doc in documents), default=0
                        ),
                    }
                else:
                    # Validate first so document errors never trigger paid model requests.
                    scan_documents(settings, knowledge_id)
                    provider = provider or ModelProvider(settings)
                    result = build_index(settings, knowledge_id, provider, rebuild=args.rebuild)
                print(json.dumps(result, ensure_ascii=False))
            except Exception as exc:
                failed = True
                print(f"{knowledge_id}: {exc}", file=sys.stderr)
    finally:
        if provider:
            provider.close()
    return 1 if failed else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(main())
