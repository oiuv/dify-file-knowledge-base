# Repository Guidelines

This is the sole contributor and agent guide. Keep README and `.env.example` consistent with behavior.

## Project Structure

- `main.py`: FastAPI retrieval, health, and documentation endpoints.
- `generate_index.py`: validation and incremental indexing CLI.
- `knowledge_service/`: configuration, parsing, splitting, filtering, providers, retrieval, and storage.
- `start_service.bat`: Windows launcher with environment setup; console must remain open.
- `scripts/query_knowledge.py`: interactive HTTP probe; live queries incur model charges.
- `tests/`: pytest suites and fake providers.
- `knowledge_base/<id>/`: UTF-8 Markdown/MDX/TXT and optional `kb_config.json`; `data/<id>.sqlite3`: indexes. Contents are Git-ignored.

## Development Commands

Use Python 3.10+; prefer 3.12 and `.venv`.

- `pip install -r requirements-dev.txt`: install dependencies.
- `python generate_index.py --all --check`: validate without model calls or writes.
- `python generate_index.py handbook`: incrementally index; embedding calls may incur charges. Add `--rebuild` to regenerate vectors.
- `python main.py` or double-click `start_service.bat`: serve HTTP, default port 8080.
- `python -m pytest -q`: offline tests.
- `python -m ruff check .` and `python -m ruff format --check .`: lint and formatting; omit `--check` to format.

## Coding Style and Tests

Use four spaces, `snake_case` functions/modules, `PascalCase` classes, and Ruff's 100-character formatting/import sorting. Name tests `test_*.py` / `test_*`; use temporary directories and fake providers. Add behavioral regressions; no numeric coverage target exists.

## Architecture Requirements

- Preserve whole documents; split only oversized inputs at headings, paragraphs, then UTF-8-safe boundaries. Never summarize, truncate, or edit sources. Preserve titles, paths, numbering. Read MDX as text; never execute imports/JSX.
- Default limits: 20,000 characters and 64 KiB including metadata; source cap 2 MiB. These are not token counts. `reject` disables splitting.
- Publish SQLite text, metadata, vectors, revision atomically. Reuse unchanged vectors; remove deleted/empty/stale records. Preserve indexes on failure; refresh caches by revision. Repeated zero embedding indices require individual retries; reject other invalid indices.
- Filter both BM25/vector routes before top-k; fuse with RRF. Cache BM25 with snapshots; preserve identifiers/CJK. Hybrid settings must not invalidate embeddings.
- Honor Dify's 18 operators, descending 0–1 scores, object metadata. Prefer rerank scores; batch merging is approximate. Without rerank, use normalized RRF or vector-only `(cosine+1)/2`.
- Model failures: 502; incompatible/legacy indexes: 503. Expansion defaults off; failures log and retain original queries. Run synchronous calls in FastAPI's thread pool.

## Commits, PRs, and Configuration

Follow Conventional Commits (`feat:`, `fix(retrieval):`). PRs explain behavior, migrations, issues, validation.

Never commit credentials, `.env`, sources, indexes. Configure models/endpoints through environment variables. Embedding model/endpoint/dimension changes require reindexing. Preserve legacy FAISS artifacts.
