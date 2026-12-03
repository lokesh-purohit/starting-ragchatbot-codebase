# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

This project uses `uv` (not pip/venv directly) and requires Python 3.13+.

```bash
# Install dependencies
uv sync

# Run the app (dev server with auto-reload, from repo root)
chmod +x run.sh && ./run.sh

# Equivalent manual start
cd backend && uv run uvicorn app:app --reload --port 8000
```

- Web UI: http://localhost:8000
- API docs (Swagger): http://localhost:8000/docs
- Requires a `.env` file in the repo root with `ANTHROPIC_API_KEY=...` (see `.env.example`).
- **Always use `uv` to run the server, manage dependencies, and run any Python file — never `pip install` or a bare `python`/`uvicorn` invocation.** Use `uv run uvicorn ...` / `uv sync` / `uv run python <file>.py`, as shown above.
- The server **must be started from `backend/`**: modules use flat imports (`from config import config`, not a package), and paths are relative to that cwd (`../docs`, `../frontend`, `./chroma_db`). Running uvicorn from the repo root will fail.
- To force re-ingestion of edited docs, stop the server and delete `backend/chroma_db/` (gitignored); it's rebuilt from `docs/` on next startup.
- Root `main.py` is a `uv init` placeholder, not the app entry point — the app is `backend/app.py:app`.

Tests live in `backend/tests/` (pytest, configured in `pyproject.toml`; run from the repo root):

```bash
uv run pytest                 # offline: the Anthropic client is mocked, no API key or cost
uv run pytest -m live         # opt-in real-API smoke test (needs ANTHROPIC_API_KEY; billed)
```

API endpoint tests (`backend/tests/test_api_endpoints.py`) run against `build_test_app()` in `conftest.py`, which mirrors `app.py`'s `/api/*` routes and Pydantic models around an injected mock `RAGSystem`, and has no static mount or ChromaDB. If you change an endpoint or response model in `app.py`, update `build_test_app` as well. The `test_test_app_api_matches_real_app` guard fails when the two drift apart.

Code quality (dev deps: black, isort, flake8; config in `pyproject.toml` and `.flake8`; run from the repo root):

```bash
./scripts/format.sh           # auto-format in place: isort, then black
./scripts/lint.sh             # check only (isort --check, black --check, flake8); non-zero on problems
./scripts/quality.sh          # lint.sh + pytest; pass --fix to run format.sh first
```

Black (line length 88) is the source of truth for formatting; isort uses the `black` profile. flake8 ignores E501 (black handles line length but doesn't split long strings like the system prompt) and E402 in `app.py` (the `warnings` filter must run before the imports). Run `./scripts/format.sh` before committing Python changes.

## Architecture

This is a Retrieval-Augmented Generation chatbot: FastAPI backend + vanilla JS frontend + ChromaDB, with Claude performing searches via **tool use** rather than a fixed retrieve-then-generate pipeline.

### Request flow

`frontend/script.js` → `POST /api/query` → `backend/app.py` → `RAGSystem.query()` (`backend/rag_system.py`) is the central orchestrator:

1. Pulls prior turns from `SessionManager` (in-memory, keyed by `session_id`, capped at `MAX_HISTORY` exchanges — history is lost on restart).
2. Calls `AIGenerator.generate_response()` (`backend/ai_generator.py`), which sends the query to Claude **with both tool definitions attached** (`search_course_content` for lesson content, `get_course_outline` for a course's title/link/lesson list from the `course_catalog` metadata) and `tool_choice: auto`. The system prompt routes outline questions to the outline tool, content questions to search, and allows **up to 2 sequential tool calls per query** (e.g. outline of course X → search for lesson 4's topic).
3. `generate_response` runs a bounded loop of up to `AIGenerator.MAX_TOOL_ROUNDS` (2) rounds. While Claude responds with `stop_reason == "tool_use"`, `_run_tool_round()` dispatches each tool_use block to `ToolManager.execute_tool()` (`backend/search_tools.py`), appends the assistant turn (unmodified, so thinking blocks survive) plus the tool results to `messages`, and calls Claude again with `tool_choice: auto` so it can reason over the results and optionally call another tool. The loop ends when Claude answers without a tool, when a tool **raises** (the exception becomes an `is_error` tool_result), or after 2 rounds; the last two cases make one final call with `tool_choice: none` (tools still declared) to force a text answer. So a query costs 1–3 API calls. Error *strings* returned by tools ("No course found…") are normal results, not failures.
4. Each tool accumulates its sources in `self.last_sources` (de-duplicated across the rounds of one query); `RAGSystem` retrieves the merged list across all tools and resets it via `ToolManager.get_last_sources()`/`reset_sources()` after each query. This is mutable shared state on long-lived singletons (`RAGSystem`, `ToolManager` are constructed once at app startup) — be careful about concurrent-request assumptions here.
   Sources are dicts `{"text": ..., "link": <url|None>}`. `CourseSearchTool` emits one per (course, lesson) with the lesson video URL via `VectorStore.get_lesson_link()`, falling back to `get_course_link()`; `CourseOutlineTool` emits the course title + course link. They must match the `Source` Pydantic model in `app.py` (the `List[str]` type hint on `RAGSystem.query` is stale). URLs go only to the UI — the context text sent to Claude contains no links.
5. Response + sources + session_id are returned to the frontend as JSON.

Session IDs are sequential in-process counters (`session_1`, `session_2`, …). The frontend's "+ New Chat" button calls `DELETE /api/session/{session_id}` (idempotent) and then clears the client-side `currentSessionId`, so the next query creates a fresh session.

Conversation history is injected as plain text into the **system prompt** ("Previous conversation: ..."), not as prior `messages` turns. The user query is wrapped as `"Answer this question about course materials: {query}"` before being sent, but the raw query is what gets stored in history.

### Frontend (`frontend/`)

Vanilla HTML/CSS/JS, no build step. Served by FastAPI's `StaticFiles` mount at `/` (registered after the `/api/*` routes so they take precedence). Assistant messages are rendered as Markdown via `marked` loaded from a CDN; user messages are HTML-escaped. `index.html` loads `script.js?v=N` — bump the version to bust browser caches after JS changes (the `DevStaticFiles` no-cache class in `app.py` is defined but not actually used by the mount).

### Vector storage (`backend/vector_store.py`)

`VectorStore` wraps ChromaDB and maintains **two separate collections**:
- `course_catalog` — one entry per course (title as ID), used only to **semantically resolve a fuzzy course name** (e.g. "MCP") to an exact title via a 1-result vector query. Metadata includes lesson titles/links serialized as a JSON string (`lessons_json`).
- `course_content` — the actual chunked lesson text, queried with optional `course_title`/`lesson_number` filters.

`CourseSearchTool.execute()` always resolves course name first (if provided), then filters `course_content` by the resolved title. If no course matches, the search returns an error rather than falling back to an unfiltered search.

### Document ingestion (`backend/document_processor.py`)

Course transcripts in `docs/*.txt` follow a fixed format parsed by `process_course_document()`:
```
Course Title: ...
Course Link: ...
Course Instructor: ...

Lesson 0: <title>
Lesson Link: ...
<lesson text...>
Lesson 1: <title>
...
```
Lesson text is split into sentences and greedily packed into chunks (`CHUNK_SIZE`/`CHUNK_OVERLAP` in `backend/config.py`), with overlap achieved by re-including trailing sentences of one chunk at the start of the next. The first chunk of each lesson is prefixed with `"Lesson {N} content: ..."` for retrieval context — note the **last lesson in a file is handled by a separate code path** that prefixes every chunk (not just the first) with `"Course {title} Lesson {N} content: ..."`; this asymmetry is pre-existing and worth knowing about if chunk-context formatting ever needs to change.

`add_course_folder()` picks up `.txt`, `.pdf`, and `.docx` files, but all are read as plain UTF-8 text — PDF/DOCX are not actually parsed. Course title is the unique ID in `course_catalog`, and content chunk IDs are `{title_with_underscores}_{chunk_index}`, so two files with the same `Course Title:` collide.

`app.py`'s FastAPI `startup` event auto-loads `../docs` into the vector store on every boot, skipping any course whose title already exists in `course_catalog` (so re-starting the server doesn't duplicate data, but also won't pick up edits to an already-ingested file without clearing the DB first — see `RAGSystem.add_course_folder(clear_existing=True)`).

### Key config (`backend/config.py`)

Single `Config` dataclass, instantiated once as `config` and threaded through `RAGSystem.__init__` into every component (`DocumentProcessor`, `VectorStore`, `AIGenerator`, `SessionManager`). Notable defaults: `CHUNK_SIZE=800`, `CHUNK_OVERLAP=100`, `MAX_RESULTS=5`, `MAX_HISTORY=2`, embedding model `all-MiniLM-L6-v2`, Claude model `claude-haiku-5-5` (cheapest current model; current models reject `temperature`, and responses can start with a `thinking` block, so read text via `AIGenerator._extract_text`), ChromaDB persisted at `./backend/chroma_db`.

### Tool abstraction (`backend/search_tools.py`)

`Tool` is an ABC (`get_tool_definition()` + `execute()`); `ToolManager` registers tools by the name in their Anthropic tool definition and dispatches `execute_tool(name, **kwargs)` by name. Implementations: `CourseSearchTool` and `CourseOutlineTool`. New tools should follow this same interface and be registered in `RAGSystem.__init__` alongside `self.search_tool`.

## Repo workflow notes

- `.claude/worktrees/` holds git worktree checkouts of other branches (gitignored). They contain full copies of the source tree — exclude them from searches and don't edit them when working on the main checkout.
- The project slash command `/implement-feature` (`.claude/commands/implement-feature.md`) is for **frontend-only** features, and requires recording the changes made in `frontend-changes.md` at the repo root.
