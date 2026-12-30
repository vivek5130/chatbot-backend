"""Read-only operational APIs plus basic document lifecycle endpoints."""

import hashlib
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.db.models import Conversation, Document, DocumentChunk, DocumentVersion, EscalationRequest, EvalCase, EvalRun, LLMRun
from app.db.session import get_session
from app.providers.gemini import GeminiModels
from app.services.chunking import chunker_metadata, split_document
from app.services.document_security import document_security_config, inspect_document_text
from app.evals.scoring import score_case
from app.controllers.chat_controller import process_chat
from app.schemas.chat_schema import ChatRequest
import json
from uuid import uuid4

router = APIRouter(tags=["documents", "observability"])
logger = logging.getLogger(__name__)

class EvalCaseInput(BaseModel):
    """Golden example: question, expected facts, abstention, and source label."""
    id: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=4000)
    expected_answer: str = Field(min_length=1, max_length=2000)
    required_facts: list[str] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)
    expected_abstained: bool = False
    expected_document_slug: str | None = None
    expected_relevant_chunk_ids: list[str] = Field(default_factory=list)

class EvalRequest(BaseModel):
    """Run a user-authored golden dataset against current retrieval and model."""
    cases: list[EvalCaseInput] = Field(min_length=1, max_length=100)

class EvalCasesSave(BaseModel):
    """Replace the tenant's editable golden-case collection."""
    cases: list[EvalCaseInput] = Field(max_length=500)

class EscalationInput(BaseModel):
    """User request to have an unsupported policy question reviewed by a person."""
    request_id: str = Field(min_length=1, max_length=80)
    conversation_id: UUID
    question: str = Field(min_length=1, max_length=4000)

@router.post("/escalations", status_code=201)
async def create_escalation(body: EscalationInput, session: AsyncSession = Depends(get_session)) -> dict:
    """Record an abstained question for human review; no external message is sent."""
    existing = await session.scalar(select(EscalationRequest).where(EscalationRequest.request_id == body.request_id))
    if existing:
        return {"id":str(existing.id),"status":existing.status,"created_at":existing.created_at.isoformat()}
    conversation = await session.get(Conversation, body.conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    row = EscalationRequest(tenant_key="assessment", request_id=body.request_id, conversation_id=body.conversation_id, question=body.question)
    session.add(row)
    await session.commit()
    return {"id":str(row.id),"status":row.status,"created_at":row.created_at.isoformat()}

@router.get("/evaluations/cases")
async def list_eval_cases(document_id: UUID | None = None, session: AsyncSession = Depends(get_session)) -> list[dict]:
    """List persisted golden cases, optionally filtered to one source document."""
    count = await session.scalar(select(func.count(EvalCase.id)).where(EvalCase.tenant_key == "assessment"))
    if not count:
        path = Path(__file__).parents[3] / "evals" / "dataset_v1.json"
        dataset = json.loads(path.read_text(encoding="utf-8"))
        for case in dataset["cases"]:
            doc = await session.scalar(select(Document).where(Document.slug == case.get("expected_document_slug"), Document.tenant_key == "assessment")) if case.get("expected_document_slug") else None
            session.add(EvalCase(tenant_key="assessment", case_key=case["id"], question=case["question"], expected_answer=case["expected_answer"],
                required_facts=case.get("required_facts", []), forbidden_facts=case.get("forbidden_facts", []), expected_abstained=case.get("expected_abstained", False),
                expected_document_slug=case.get("expected_document_slug"), document_id=doc.id if doc else None, expected_relevant_chunk_ids=case.get("expected_relevant_chunk_ids", [])))
        await session.commit()
    statement = select(EvalCase).where(EvalCase.tenant_key == "assessment", EvalCase.is_active.is_(True))
    if document_id:
        statement = statement.where(EvalCase.document_id == document_id)
    rows = (await session.execute(statement
        .order_by(EvalCase.case_key))).scalars().all()
    return [{"id":r.case_key,"question":r.question,"expected_answer":r.expected_answer,"required_facts":r.required_facts,
        "forbidden_facts":r.forbidden_facts,"expected_abstained":r.expected_abstained,"expected_document_slug":r.expected_document_slug,
        "expected_relevant_chunk_ids":r.expected_relevant_chunk_ids} for r in rows]

@router.put("/evaluations/cases")
async def save_eval_cases(body: EvalCasesSave, session: AsyncSession = Depends(get_session)) -> list[dict]:
    """Persist the complete editable case collection in the database."""
    incoming = {case.id:case for case in body.cases}
    existing = (await session.execute(select(EvalCase).where(EvalCase.tenant_key == "assessment"))).scalars().all()
    existing_by_key = {row.case_key:row for row in existing}
    for key, case in incoming.items():
        row = existing_by_key.get(key)
        document = await session.scalar(select(Document).where(Document.slug == case.expected_document_slug, Document.tenant_key == "assessment")) if case.expected_document_slug else None
        if row is None:
            row = EvalCase(tenant_key="assessment", case_key=key, question=case.question, expected_answer=case.expected_answer)
            session.add(row)
        row.question=case.question; row.expected_answer=case.expected_answer; row.required_facts=case.required_facts
        row.forbidden_facts=case.forbidden_facts; row.expected_abstained=case.expected_abstained
        row.expected_document_slug=case.expected_document_slug; row.document_id=document.id if document else None
        row.expected_relevant_chunk_ids=case.expected_relevant_chunk_ids
        row.is_active=True
    await session.commit()
    return await list_eval_cases(session=session)

@router.put("/evaluations/cases/{case_key}")
async def save_eval_case(case_key: str, case: EvalCaseInput, session: AsyncSession = Depends(get_session)) -> dict:
    """Create or update one case without replacing other document suites."""
    case_key = case_key.strip()
    row = await session.scalar(select(EvalCase).where(EvalCase.tenant_key == "assessment", EvalCase.case_key == case_key))
    document = await session.scalar(select(Document).where(Document.tenant_key == "assessment", Document.slug == case.expected_document_slug)) if case.expected_document_slug else None
    if row is None:
        row = EvalCase(tenant_key="assessment", case_key=case_key, question=case.question, expected_answer=case.expected_answer)
        session.add(row)
    row.question=case.question; row.expected_answer=case.expected_answer; row.required_facts=case.required_facts
    row.forbidden_facts=case.forbidden_facts; row.expected_abstained=case.expected_abstained
    row.expected_document_slug=case.expected_document_slug; row.document_id=document.id if document else None
    row.expected_relevant_chunk_ids=case.expected_relevant_chunk_ids; row.is_active=True
    await session.commit()
    return {"id":row.case_key,"question":row.question,"expected_answer":row.expected_answer,"required_facts":row.required_facts,
        "forbidden_facts":row.forbidden_facts,"expected_abstained":row.expected_abstained,"expected_document_slug":row.expected_document_slug,
        "expected_relevant_chunk_ids":row.expected_relevant_chunk_ids}

@router.delete("/evaluations/cases/{case_key}", status_code=204)
async def delete_eval_case(case_key: str, session: AsyncSession = Depends(get_session)) -> None:
    """Soft-delete one editable case while retaining historical run snapshots."""
    row = await session.scalar(select(EvalCase).where(EvalCase.tenant_key == "assessment", EvalCase.case_key == case_key))
    if row is None:
        raise HTTPException(status_code=404, detail="Evaluation case not found")
    row.is_active=False
    await session.commit()

@router.get("/evaluations/default-dataset")
async def default_dataset() -> dict:
    """Return the versioned assignment dataset as an editable starting point."""
    path = Path(__file__).parents[3] / "evals" / "dataset_v1.json"
    return json.loads(path.read_text(encoding="utf-8"))

@router.post("/evaluations/run")
async def run_custom_evaluation(body: EvalRequest, session: AsyncSession = Depends(get_session), settings: Settings = Depends(get_settings)) -> dict:
    """Run supplied cases and persist one result row per case."""
    run_id = uuid4(); outputs = []
    run_mode = "interactive"
    models = GeminiModels(settings)
    eval_settings = settings.model_copy(update={"include_retrieval_trace": True})
    for case in body.cases:
        started = time.perf_counter()
        request_id = None
        run_error = None
        try:
            response = await process_chat(ChatRequest(message=case.question), session, eval_settings, models)
            trace = response.retrieval_trace or []
            retrieved_ids = [item.chunk_id for item in trace]
            cited_slugs = [citation.document_slug for citation in response.citations]
            cited_chunk_ids = [citation.chunk_id for citation in response.citations]
            actual_answer = response.answer
            actual_abstained = response.abstained
            request_id = response.request_id
            duration_ms = response.duration_ms or round((time.perf_counter() - started) * 1000)
        except HTTPException as exc:
            # Preserve one scored row per case even when the provider is flaky.
            trace = []
            retrieved_ids = []
            cited_slugs = []
            cited_chunk_ids = []
            actual_answer = f"Evaluation request failed (HTTP {exc.status_code})."
            actual_abstained = True
            duration_ms = round((time.perf_counter() - started) * 1000)
            run_error = f"model request failed with HTTP {exc.status_code}"
        relevant_ids = []
        if case.expected_document_slug:
            relevant_ids = [str(cid) for cid in (await session.execute(select(DocumentChunk.id).join(Document, Document.id == DocumentChunk.document_id).join(DocumentVersion, DocumentVersion.id == DocumentChunk.document_version_id).where(Document.slug == case.expected_document_slug, DocumentVersion.status == "published"))).scalars().all()]
        if case.expected_relevant_chunk_ids:
            relevant_ids = case.expected_relevant_chunk_ids
        score = score_case(expected_abstained=case.expected_abstained, actual_abstained=actual_abstained,
            required_facts=case.required_facts, forbidden_facts=case.forbidden_facts,
            expected_document_slug=case.expected_document_slug, actual_answer=actual_answer,
            citation_slugs=cited_slugs, relevant_chunk_ids=relevant_ids, retrieved_chunk_ids=retrieved_ids)
        failure_reason = score.failure_reason
        if run_error:
            failure_reason = f"{failure_reason}; {run_error}" if failure_reason else run_error
        row = EvalRun(run_id=run_id, run_mode=run_mode, request_id=request_id, dataset_version="user-edited",
            case_id=case.id, question=case.question, expected_answer=case.expected_answer, actual_answer=actual_answer,
            expected_abstained=case.expected_abstained, actual_abstained=actual_abstained,
            expected_document_slug=case.expected_document_slug, expected_relevant_chunk_ids=relevant_ids,
            retrieved_chunk_ids=retrieved_ids, actual_citation_chunk_ids=cited_chunk_ids,
            retrieval_precision=score.precision, retrieval_recall=score.recall, retrieval_f1=score.f1,
            citation_correct=score.citation_correct, answer_correct=score.answer_correct, duration_ms=duration_ms,
            passed=score.passed, failure_reason=failure_reason, model=settings.llm_model, embedding_model=settings.embedding_model,
            prompt_version="policy-grounding-v2", chunker_name=settings.chunking_strategy, retrieval_mode=settings.retrieval_mode)
        session.add(row); await session.commit()
        outputs.append({"case_id":case.id,"question":case.question,"expected":case.expected_answer,"actual":actual_answer,
            "passed":score.passed,"failure_reason":failure_reason,"precision":score.precision,"recall":score.recall,
            "f1":score.f1,"duration_ms":duration_ms,"retrieved_chunk_ids":retrieved_ids})
    passed = sum(item["passed"] for item in outputs)
    return {"run_id":str(run_id),"run_mode":run_mode,"score":passed,"total":len(outputs),"cases":outputs}


@router.post("/evaluations/simulate-known-failure")
async def simulate_known_failure(session: AsyncSession = Depends(get_session)) -> dict:
    """Clone the latest passing ten-case run and inject the known 21-day error.

    This demonstration reuses saved retrieval results and runs the same scorer,
    so it is fast and deterministic. It does not call the LLM or change chat.
    """
    dataset_path = Path(__file__).parents[3] / "evals" / "dataset_v1.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    expected_ids = {case["id"] for case in dataset["cases"]}
    fixture_case_id = "bereavement-12-days"
    if len(expected_ids) != 10 or fixture_case_id not in expected_ids:
        raise HTTPException(status_code=500, detail="The assignment evaluation dataset must contain ten cases and the bereavement case.")

    candidate_ids = (await session.execute(
        select(EvalRun.run_id, func.max(EvalRun.created_at).label("last_run"))
        .where(EvalRun.run_mode.in_(["live", "interactive"]))
        .group_by(EvalRun.run_id)
        .order_by(func.max(EvalRun.created_at).desc())
    )).all()
    baseline = None
    for candidate_id, _ in candidate_ids:
        rows = (await session.execute(select(EvalRun).where(EvalRun.run_id == candidate_id))).scalars().all()
        if len(rows) == 10 and {row.case_id for row in rows} == expected_ids and all(row.passed for row in rows):
            baseline = rows
            break
    if baseline is None:
        raise HTTPException(status_code=409, detail="Run all ten assignment tests successfully first, then simulate the failure.")

    run_id = uuid4()
    outputs = []
    for source in baseline:
        values = {
            column.name: getattr(source, column.name)
            for column in EvalRun.__table__.columns
            if column.name not in {"id", "run_id", "run_mode", "request_id", "dataset_version", "created_at"}
        }
        values.update(
            id=uuid4(),
            run_id=run_id,
            run_mode="simulated-known-failure",
            request_id=None,
            dataset_version=f"{dataset['version']}-simulated",
            duration_ms=0,
        )
        if source.case_id == fixture_case_id:
            simulated_answer = "The policy provides 21 days of paid bereavement leave."
            score = score_case(
                expected_abstained=source.expected_abstained,
                actual_abstained=False,
                required_facts=next(case["required_facts"] for case in dataset["cases"] if case["id"] == fixture_case_id),
                forbidden_facts=next(case["forbidden_facts"] for case in dataset["cases"] if case["id"] == fixture_case_id),
                expected_document_slug=source.expected_document_slug,
                actual_answer=simulated_answer,
                citation_slugs=[source.expected_document_slug] if source.citation_correct and source.expected_document_slug else [],
                relevant_chunk_ids=source.expected_relevant_chunk_ids,
                retrieved_chunk_ids=source.retrieved_chunk_ids,
            )
            fixture_note = "simulated evaluator fixture: answer set to 21 days; policy says 12"
            failure_reason = f"{score.failure_reason}; {fixture_note}" if score.failure_reason else fixture_note
            values.update(
                actual_answer=simulated_answer,
                actual_abstained=False,
                answer_correct=score.answer_correct,
                citation_correct=score.citation_correct,
                retrieval_precision=score.precision,
                retrieval_recall=score.recall,
                retrieval_f1=score.f1,
                passed=score.passed,
                failure_reason=failure_reason,
            )
            output = {"case_id":source.case_id,"question":source.question,"expected":source.expected_answer,
                      "actual":simulated_answer,"passed":score.passed,"failure_reason":failure_reason,
                      "precision":score.precision,"recall":score.recall,"f1":score.f1,"duration_ms":0,
                      "retrieved_chunk_ids":source.retrieved_chunk_ids}
        else:
            output = {"case_id":source.case_id,"question":source.question,"expected":source.expected_answer,
                      "actual":source.actual_answer,"passed":source.passed,"failure_reason":source.failure_reason,
                      "precision":source.retrieval_precision,"recall":source.retrieval_recall,
                      "f1":source.retrieval_f1,"duration_ms":0,"retrieved_chunk_ids":source.retrieved_chunk_ids}
        session.add(EvalRun(**values))
        outputs.append(output)

    await session.commit()
    passed = sum(item["passed"] for item in outputs)
    def average(key: str) -> float | None:
        values_for_key = [item[key] for item in outputs if item[key] is not None]
        return round(sum(values_for_key) / len(values_for_key), 3) if values_for_key else None
    return {
        "run_id": str(run_id),
        "run_mode": "simulated-known-failure",
        "simulation_note": "This 10-case demo reuses the latest successful run and changes only the bereavement answer to 21 days for scoring. No new model call is made, and live chat is unchanged.",
        "score": passed,
        "total": len(outputs),
        "precision": average("precision"),
        "recall": average("recall"),
        "f1": average("f1"),
        "cases": outputs,
    }


@router.get("/observability/runs")
async def recent_runs(limit: int = 30, session: AsyncSession = Depends(get_session)) -> list[dict]:
    """Return recent model runs with exact persisted retrieval context metadata."""
    limit = min(max(limit, 1), 100)
    rows = (await session.execute(select(LLMRun).order_by(LLMRun.created_at.desc()).limit(limit))).scalars().all()
    return [{"request_id": r.request_id, "model": r.model, "status": r.status, "duration_ms": r.duration_ms,
             "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "total_tokens": r.total_tokens,
             "stage_timings_ms": r.stage_timings_ms,
             "tokens_estimated": r.tokens_estimated, "error_code": r.error_code, "context_hash": r.context_hash,
             "cited_chunk_ids": r.cited_chunk_ids, "context_chunks": r.context_chunks, "created_at": r.created_at.isoformat()} for r in rows]


@router.get("/evaluations")
async def recent_evaluations(limit: int = 100, run_id: UUID | None = None, session: AsyncSession = Depends(get_session)) -> dict:
    """Return most recent evaluation batch with per-case metrics and failures."""
    limit = min(max(limit, 1), 500)
    latest = run_id or await session.scalar(select(EvalRun.run_id).order_by(EvalRun.created_at.desc()).limit(1))
    if latest is None:
        return {"run_id": None, "run_mode": None, "score": 0, "total": 0, "precision": None, "recall": None, "f1": None, "cases": []}
    rows = (await session.execute(select(EvalRun).where(EvalRun.run_id == latest).order_by(EvalRun.case_id).limit(limit))).scalars().all()
    total = len(rows); passed = sum(r.passed for r in rows)
    def avg(attr):
        values = [getattr(r, attr) for r in rows if getattr(r, attr) is not None]
        return round(sum(values) / len(values), 3) if values else None
    return {"run_id": str(latest), "run_mode": rows[0].run_mode if rows else None, "score": passed, "total": total,
            "precision": avg("retrieval_precision"), "recall": avg("retrieval_recall"), "f1": avg("retrieval_f1"),
            "cases": [{"case_id":r.case_id,"question":r.question,"expected":r.expected_answer,"actual":r.actual_answer,
                       "passed":r.passed,"failure_reason":r.failure_reason,"precision":r.retrieval_precision,
                       "recall":r.retrieval_recall,"f1":r.retrieval_f1,"duration_ms":r.duration_ms,
                       "retrieved_chunk_ids":r.retrieved_chunk_ids,"citation_correct":r.citation_correct,"answer_correct":r.answer_correct} for r in rows]}


@router.get("/evaluations/runs")
async def evaluation_history(limit: int = 20, session: AsyncSession = Depends(get_session)) -> list[dict]:
    """List previous evaluation batches so results remain inspectable after reruns."""
    limit = min(max(limit, 1), 100)
    rows = (await session.execute(select(EvalRun).order_by(EvalRun.created_at.desc()).limit(limit * 100))).scalars().all()
    batches: dict[str, list[EvalRun]] = {}
    for row in rows:
        batches.setdefault(str(row.run_id), []).append(row)
        if len(batches) >= limit and str(row.run_id) not in batches:
            break
    output = []
    for run_id, batch in list(batches.items())[:limit]:
        output.append({"run_id":run_id,"run_mode":batch[0].run_mode,"created_at":batch[0].created_at.isoformat(),
                       "score":sum(row.passed for row in batch),"total":len(batch)})
    return output


class DocumentActivity(BaseModel):
    active: bool


@router.put("/documents/{document_id}/activity")
async def set_document_activity(document_id: UUID, payload: DocumentActivity,
                                session: AsyncSession = Depends(get_session)) -> dict:
    """Change eligibility for retrieval while retaining the indexed chunks."""
    status = "published" if payload.active else "inactive"
    result = await session.execute(
        update(Document)
        .where(Document.id == document_id, Document.tenant_key == "assessment")
        .values(status=status)
        .returning(Document.status)
    )
    if result.scalar_one_or_none() is None:
        raise HTTPException(status_code=404, detail="Document not found")
    await session.commit()
    return {"status": status}


class DocumentUpdate(BaseModel):
    """Replacement document text saved as a newly indexed version."""
    content: str = Field(min_length=1, max_length=2_000_000)


async def replace_document_text(document_id: UUID, content: str, session: AsyncSession, settings: Settings) -> dict:
    """Create and publish a newly chunked version, then archive the old one."""
    document = await session.scalar(select(Document).where(Document.id == document_id, Document.tenant_key == "assessment"))
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    content = content.strip()
    if not content:
        raise HTTPException(status_code=400, detail="Document cannot be empty")
    digest = hashlib.sha256(content.encode()).hexdigest()
    label = digest[:16]
    existing = await session.scalar(select(DocumentVersion).where(DocumentVersion.document_id == document.id, DocumentVersion.version_label == label))
    if existing:
        raise HTTPException(status_code=409, detail="This exact document version is already indexed")
    models = GeminiModels(settings)
    indexed_content, findings = inspect_document_text(
        content, settings.document_injection_regexes, enabled=settings.document_injection_scan_enabled
    )
    parts = split_document(indexed_content, {"document_slug": document.slug}, settings, models.document_embeddings)
    try:
        vectors = await _reuse_or_embed(parts, session, settings, models)
        await session.execute(select(DocumentVersion).where(DocumentVersion.document_id == document.id, DocumentVersion.status == "published").with_for_update())
        await session.execute(update(DocumentVersion).where(DocumentVersion.document_id == document.id, DocumentVersion.status == "published").values(status="archived"))
        version = DocumentVersion(document_id=document.id, version_label=label, status="published", source_text=content, content_hash=digest, security_findings=findings)
        session.add(version)
        await session.flush()
        config = {**chunker_metadata(settings), "embedding_model": settings.embedding_model, "document_security": document_security_config(settings)}
        for index, (part, vector) in enumerate(zip(parts, vectors, strict=True)):
            session.add(DocumentChunk(document_id=document.id, document_version_id=version.id, ordinal=index, section=part.metadata.get("heading_2") or part.metadata.get("heading_1"), content=part.page_content, content_hash=hashlib.sha256(part.page_content.encode()).hexdigest(), embedding=vector, embedding_model=settings.embedding_model, chunker_name=settings.chunking_strategy, chunker_config=config))
        await session.commit()
        if findings:
            logger.warning("document_security_findings", extra={"document_id": str(document.id), "finding_codes": [item["code"] for item in findings]})
        return {"id": str(document.id), "slug": document.slug, "title": document.title, "version": label, "chunks": len(parts), "security_findings": findings}
    except Exception:
        await session.rollback()
        raise


@router.get("/documents/{document_id}")
async def get_document(document_id: UUID, session: AsyncSession = Depends(get_session)) -> dict:
    """Return source text and published chunks for the document editor."""
    row = await session.scalar(select(Document).where(Document.id == document_id, Document.tenant_key == "assessment"))
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found")
    version = await session.scalar(select(DocumentVersion).where(DocumentVersion.document_id == row.id, DocumentVersion.status == "published"))
    if version is None:
        raise HTTPException(status_code=404, detail="No published document version")
    chunks = (await session.execute(select(DocumentChunk).where(DocumentChunk.document_version_id == version.id).order_by(DocumentChunk.ordinal))).scalars().all()
    return {"id": str(row.id), "title": row.title, "slug": row.slug, "version": version.version_label, "content": version.source_text,
            "security_findings": version.security_findings or [],
            "chunks": [{"chunk_id": str(c.id), "ordinal": c.ordinal, "section": c.section, "content": c.content} for c in chunks]}


async def _reuse_or_embed(parts, session: AsyncSession, settings: Settings, models: GeminiModels) -> list[list[float]]:
    """Reuse exact chunk vectors with matching embedding config; embed only misses.

    Hashes include exact UTF-8 chunk text. Model and chunker settings are checked
    separately so vectors are never reused across incompatible index versions.
    """
    hashes = [hashlib.sha256(part.page_content.encode()).hexdigest() for part in parts]
    rows = (await session.execute(select(DocumentChunk.content_hash, DocumentChunk.embedding)
        .where(DocumentChunk.content_hash.in_(hashes), DocumentChunk.embedding_model == settings.embedding_model,
               DocumentChunk.chunker_name == settings.chunking_strategy))).all()
    cache = {content_hash: list(embedding) for content_hash, embedding in rows}
    missing_indexes = [i for i, key in enumerate(hashes) if key not in cache]
    if missing_indexes:
        new_vectors = await models.embed_documents([parts[i].page_content for i in missing_indexes])
        for i, vector in zip(missing_indexes, new_vectors, strict=True):
            cache[hashes[i]] = vector
    return [cache[key] for key in hashes]


@router.put("/documents/{document_id}")
async def update_document(document_id: UUID, body: DocumentUpdate, session: AsyncSession = Depends(get_session), settings: Settings = Depends(get_settings)) -> dict:
    """Save edited source text by creating a replacement indexed version."""
    return await replace_document_text(document_id, body.content, session, settings)


@router.get("/documents")
async def list_documents(session: AsyncSession = Depends(get_session)) -> list[dict]:
    """List current document versions and indexed chunk counts."""
    rows = (await session.execute(
        select(Document, DocumentVersion, func.count(DocumentChunk.id))
        .outerjoin(DocumentVersion, (DocumentVersion.document_id == Document.id) & (DocumentVersion.status == "published"))
        .outerjoin(DocumentChunk, DocumentChunk.document_version_id == DocumentVersion.id)
        .where(Document.tenant_key == "assessment")
        .group_by(Document.id, DocumentVersion.id)
        .order_by(Document.created_at.desc())
    )).all()
    return [{"id": str(doc.id), "slug": doc.slug, "title": doc.title, "status": doc.status,
             "version": version.version_label if version else None, "chunks": count,
             "security_findings": version.security_findings or [] if version else [],
             "created_at": doc.created_at.isoformat()} for doc, version, count in rows]


@router.get("/documents/chunks/{chunk_id}")
async def get_chunk(chunk_id: UUID, session: AsyncSession = Depends(get_session)) -> dict:
    """Return full text and trace metadata for one cited chunk."""
    row = (await session.execute(select(DocumentChunk, Document, DocumentVersion)
        .join(Document, Document.id == DocumentChunk.document_id)
        .join(DocumentVersion, DocumentVersion.id == DocumentChunk.document_version_id)
        .where(DocumentChunk.id == chunk_id))).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Chunk not found")
    chunk, doc, version = row
    return {"chunk_id": str(chunk.id), "document_id": str(doc.id), "document_title": doc.title,
            "document_slug": doc.slug, "version": version.version_label, "section": chunk.section,
            "ordinal": chunk.ordinal, "content": chunk.content}


@router.delete("/documents/{document_id}", status_code=204)
async def delete_document(document_id: UUID, session: AsyncSession = Depends(get_session)) -> None:
    """Remove a document and its versions/chunks from the searchable corpus."""
    result = await session.execute(delete(Document).where(Document.id == document_id, Document.tenant_key == "assessment"))
    if not result.rowcount:
        raise HTTPException(status_code=404, detail="Document not found")
    await session.commit()


@router.post("/documents", status_code=201)
async def upload_document(
    file: UploadFile = File(...), session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> dict:
    """Extract text, then chunk, embed, and publish a supported document."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".md", ".txt", ".pdf", ".docx"}:
        raise HTTPException(status_code=415, detail="Upload a .md, .txt, .pdf, or .docx document")
    raw = await file.read(2_000_001)
    if len(raw) > 2_000_000:
        raise HTTPException(status_code=413, detail="File exceeds the 2 MB limit")
    try:
        if suffix == ".pdf":
            from io import BytesIO
            from pypdf import PdfReader
            content = "\n\n".join((page.extract_text() or "") for page in PdfReader(BytesIO(raw)).pages).strip()
        elif suffix == ".docx":
            from io import BytesIO
            from docx import Document as WordDocument
            word_doc = WordDocument(BytesIO(raw))
            content = "\n\n".join(p.text for p in word_doc.paragraphs if p.text.strip()).strip()
        else:
            content = raw.decode("utf-8").strip()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not extract text from this {suffix} file") from exc
    if not content:
        raise HTTPException(status_code=400, detail="No extractable text found. Scanned PDFs need OCR before upload.")
    filename = Path(file.filename or "document.md").stem
    slug = re.sub(r"[^a-z0-9]+", "-", filename.lower()).strip("-")[:120] or "document"
    existing = await session.scalar(select(Document).where(Document.tenant_key == "assessment", Document.slug == slug))
    if existing:
        raise HTTPException(status_code=409, detail="A document with this filename already exists")
    models = GeminiModels(settings)
    indexed_content, findings = inspect_document_text(
        content, settings.document_injection_regexes, enabled=settings.document_injection_scan_enabled
    )
    docs = split_document(indexed_content, {"document_slug": slug}, settings, models.document_embeddings)
    try:
        vectors = await _reuse_or_embed(docs, session, settings, models)
        digest = hashlib.sha256(content.encode()).hexdigest()
        document = Document(tenant_key="assessment", slug=slug, title=next((line[2:].strip() for line in content.splitlines() if line.startswith("# ")), filename), document_type="policy", status="published")
        session.add(document)
        await session.flush()
        version = DocumentVersion(document_id=document.id, version_label=digest[:16], status="published", source_text=content, content_hash=digest, security_findings=findings)
        session.add(version)
        await session.flush()
        config = {**chunker_metadata(settings), "embedding_model": settings.embedding_model, "document_security": document_security_config(settings)}
        for index, (part, vector) in enumerate(zip(docs, vectors, strict=True)):
            session.add(DocumentChunk(document_id=document.id, document_version_id=version.id, ordinal=index,
                section=part.metadata.get("heading_2") or part.metadata.get("heading_1"), content=part.page_content,
                content_hash=hashlib.sha256(part.page_content.encode()).hexdigest(), embedding=vector,
                embedding_model=settings.embedding_model, chunker_name=settings.chunking_strategy, chunker_config=config))
        await session.commit()
        if findings:
            logger.warning("document_security_findings", extra={"document_id": str(document.id), "finding_codes": [item["code"] for item in findings]})
        return {"id": str(document.id), "slug": slug, "title": document.title, "chunks": len(docs), "version": version.version_label, "security_findings": findings}
    except Exception:
        await session.rollback()
        raise


@router.get("/metrics")
async def metrics(session: AsyncSession = Depends(get_session)) -> dict:
    """Aggregate model usage and latency into daily dashboard series."""
    since = datetime.now(timezone.utc) - timedelta(days=14)
    rows = (await session.execute(select(LLMRun).where(LLMRun.created_at >= since).order_by(LLMRun.created_at))).scalars().all()
    daily: dict[str, dict[str, int]] = {}
    for run in rows:
        key = run.created_at.date().isoformat()
        item = daily.setdefault(key, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0})
        item["calls"] += 1
        item["input_tokens"] += run.input_tokens or 0
        item["output_tokens"] += run.output_tokens or 0
        item["latency_ms"] += run.duration_ms
    calls = len(rows)
    return {"calls": calls, "input_tokens": sum(r.input_tokens or 0 for r in rows),
            "output_tokens": sum(r.output_tokens or 0 for r in rows),
            "avg_tokens_per_call": round(sum((r.total_tokens or 0) for r in rows) / calls, 1) if calls else 0,
            "avg_latency_ms": round(sum(r.duration_ms for r in rows) / calls) if calls else 0,
            "daily": [{"date": key, **value, "avg_latency_ms": round(value["latency_ms"] / value["calls"])} for key, value in sorted(daily.items())]}
