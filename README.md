# Policy Chatbot Backend

FastAPI backend for a fictional company AI assistant. The backend will own policy retrieval, grounded answer generation, conversation persistence, evaluation, and safe operational traces. The web frontend is intentionally a later phase.

See the repository-level [build plan](../PLAN.md) for architecture, assessment cases, schema, guardrails, evaluation metrics, and delivery phases.

## Local configuration

Copy `.env.example` to `.env` and set values locally. Gemini is the default for generation and embeddings (`gemini-3.5-flash-lite` and `models/gemini-embedding-001`). The existing `GEMINI_API_KEY` and `SUPABASE_DB_URL` names are supported. Never commit `.env` or expose Supabase database credentials/provider keys in a browser.

Settings use the `POLICY_BOT_` prefix, with compatibility aliases for the existing Gemini and Supabase environment variable names. Chunking strategy (`recursive`, `fixed`, `semantic`), chunk parameters, Gemini model names, retrieval parameters, and timeouts are configurable. Indexed chunks must record their strategy/version and embedding model/dimensions so re-indexing is reproducible. Gemini's LangChain embedding integration currently returns 3072 dimensions; changing embedding models/dimensions requires re-indexing and a matching schema migration.

## Current implementation

- FastAPI app with liveness endpoint at `GET /health/live`.
- Typed settings in `app/core/config.py`.
- Request, answer, citation, and retrieval trace contracts in `app/schemas/chat_schema.py`.
- LangChain splitter selection in `app/services/chunking.py`: recursive, fixed character splitting, and experimental semantic splitting.
- Gemini chat/embedding adapters through `langchain-google-genai`.
- LangGraph retrieve, answer, and persistence workflow.
- Supabase SQLAlchemy models and an initial Alembic migration.
- Fictional policy corpus and a ten-question evaluation runner.

## Build and run

From this directory, use the existing `.env` values `GEMINI_API_KEY` and `SUPABASE_DB_URL`, then:

```powershell
uv run alembic upgrade head
uv run python -m app.scripts.ingest_documents
uv run uvicorn app.main:app --reload
```

Chat endpoint: `POST /api/v1/chat`. Liveness: `GET /health/live`. Readiness: `GET /api/v1/health/ready`.

Run the ten-question live evaluation and write one typed row per case to `eval_runs`:

```powershell
uv run python -m app.evals.run
```

To demonstrate that the exact-value evaluator catches 21 days against the 12-day gold answer:

```powershell
uv run python -m app.evals.run --seed-known-failure
```

That run exercises live retrieval and generation, then applies a named deterministic failure fixture to case 2 so the failure appears even if Gemini answers correctly. Reports are written to `eval_reports/`.

Latest completed runs:

- Live Gemini run: **10/10** — [report](eval_reports/47533e8d-2264-4087-977c-68dc67b79d12.md)
- Seeded 21-vs-12 failure: **9/10**, with the mismatch marked FAIL — [report](eval_reports/9c8b3b9f-022e-45a3-a39a-fc9c74fa41f0.md)
- Reflection: [ASSESSMENT_REFLECTION.md](ASSESSMENT_REFLECTION.md)

The chat route uses LangGraph retrieve, grounded-answer, and persist nodes. Its call-level trace uses one `llm_runs` row per Gemini generation call with ordered context chunk metadata in JSONB, including source IDs, scores, token counts, and duration. Join those IDs to immutable `document_chunks` rows to inspect the exact source text.
