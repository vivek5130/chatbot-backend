# Policy Chatbot Backend

FastAPI backend for a fictional company AI assistant. The backend will own policy retrieval, grounded answer generation, conversation persistence, evaluation, and safe operational traces. The web frontend is intentionally a later phase.

## Local configuration

Copy `.env.example` to `.env` and set values locally. Gemini is the default for generation and embeddings (`gemini-3.5-flash-lite` and `models/gemini-embedding-001`). The existing `GEMINI_API_KEY` and `SUPABASE_DB_URL` names are supported. Never commit `.env` or expose Supabase database credentials/provider keys in a browser.

Settings use the `POLICY_BOT_` prefix, with compatibility aliases for the existing Gemini and Supabase environment variable names. Chunking strategy (`recursive`, `fixed`, `semantic`), chunk parameters, Gemini model names, retrieval parameters, and timeouts are configurable. Indexed chunks must record their strategy/version and embedding model/dimensions so re-indexing is reproducible. Gemini's LangChain embedding integration currently returns 3072 dimensions; changing embedding models/dimensions requires re-indexing and a matching schema migration.

Document ingestion applies Unicode NFKC normalization and replaces invisible/control characters with spaces in indexed text. The original extracted text remains stored unchanged in `document_versions.source_text`. Configurable regex rules (`POLICY_BOT_DOCUMENT_INJECTION_REGEXES`, a JSON object mapping finding codes to Python regexes) flag instruction-like content for review; they do not delete matched policy text. Set `POLICY_BOT_DOCUMENT_INJECTION_SCAN_ENABLED=false` only to disable these advisory scan warnings. The chat prompt separately treats user questions and retrieved chunks as untrusted data and instructs the model not to follow directions found in a document. These measures reduce risk but cannot guarantee that every prompt injection is caught.

## Current implementation

- FastAPI app with liveness endpoint at `GET /health/live`.
- Typed settings in `app/core/config.py`.
- Request, answer, citation, and retrieval trace contracts in `app/schemas/chat_schema.py`.
- LangChain splitter selection in `app/services/chunking.py`: recursive, fixed character splitting, and experimental semantic splitting.
- Gemini chat/embedding adapters through `langchain-google-genai`.
- LangGraph retrieve, answer, and persistence workflow.
- Document normalization and configurable regex-based prompt-injection review findings, persisted on each document version and visible in the Documents tab.
- Supabase SQLAlchemy models and an initial Alembic migration.
- Fictional policy corpus and a ten-question evaluation runner.

## Build and run

From this directory, use the existing `.env` values `GEMINI_API_KEY` and `SUPABASE_DB_URL`, then:

```powershell
uv run alembic upgrade head
uv run python -m app.scripts.ingest_documents
uv run uvicorn app.main:app --reload
```

The prompt-injection review findings use migration `20261230_0006_document_security_findings`; apply the migration before uploading or re-indexing documents with this version of the backend.

Chat endpoint: `POST /api/v1/chat`. Liveness: `GET /health/live`. Readiness: `GET /api/v1/health/ready`.

Run the ten-question live evaluation and write one typed row per case to `eval_runs`:

```powershell
uv run python -m app.evals.run
```

For the screen recording, open the Evaluations tab and click **Simulate 21-day failure** after a passing ten-case run. The UI clones that run, changes only the bereavement answer to 21 days for scoring, and shows 9/10 with the failure reason. It makes no new model call and does not change Chat behavior.

The CLI fixture is also available to repeat the full live set with one injected bad answer:

```powershell
uv run python -m app.evals.run --seed-known-failure
```

That command exercises live retrieval and generation, then applies a named deterministic failure fixture to case 2. A provider/API failure in another case is also reported as a failure. Reports are written to `eval_reports/`.

Verified assignment runs:

- Live Gemini run: **10/10** — [report](eval_reports/c77b11a8-c131-47b2-87f9-32bab46be8d0.md)
- Simulated 21-vs-12 failure: **9/10**, with the mismatch marked FAIL — [report](eval_reports/assignment_failure_demo.md)
- Reflection: [ASSESSMENT_REFLECTION.md](ASSESSMENT_REFLECTION.md)

The chat route uses LangGraph retrieve, grounded-answer, and persist nodes. Its call-level trace uses one `llm_runs` row per Gemini generation call with ordered context chunk metadata in JSONB, including source IDs, scores, token counts, and duration. Join those IDs to immutable `document_chunks` rows to inspect the exact source text.
