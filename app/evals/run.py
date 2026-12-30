"""Run the versioned ten-question evaluation and write a readable report.

Usage: `python -m app.evals.run` for the live Gemini run. Add
`--seed-known-failure` to force the known 21-day fixture into case 2, proving
that the scorer rejects it against the authoritative 12-day answer.
"""

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import select

from app.controllers.chat_controller import process_chat
from app.core.config import get_settings
from app.db.models import Document, DocumentChunk, DocumentVersion, EvalRun
from app.db.session import session_factory
from app.evals import scoring
from app.providers.gemini import GeminiModels
from app.schemas.chat_schema import ChatRequest

DATASET_PATH = Path(__file__).with_name("dataset_v1.json")
REPORT_DIRECTORY = Path(__file__).parents[2] / "eval_reports"


def macro_average(values: list[float | None]) -> float | None:
    """Average only defined metric values."""
    defined = [value for value in values if value is not None]
    return sum(defined) / len(defined) if defined else None


async def run(seed_known_failure: bool) -> None:
    """Execute cases, persist one typed result row per case, and print a report."""
    if session_factory is None:
        raise RuntimeError("Set SUPABASE_DB_URL before running evaluations")
    settings = get_settings().model_copy(update={"include_retrieval_trace": True})
    models = GeminiModels(settings)
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if len(dataset["cases"]) != 10:
        raise RuntimeError(f"The assignment regression set must contain exactly 10 cases, found {len(dataset['cases'])}")
    run_id = uuid.uuid4()
    run_mode = "live+seeded-failure-fixture" if seed_known_failure else "live"
    cases: list[dict[str, object]] = []

    async with session_factory() as session:
        for case in dataset["cases"]:
            started = time.perf_counter()
            run_error = None
            try:
                response = await process_chat(
                    ChatRequest(message=case["question"]),
                    session=session,
                    settings=settings,
                    models=models,
                )
                actual_answer = response.answer
                actual_abstained = response.abstained
                citation_slugs = [citation.document_slug for citation in response.citations]
                actual_citation_chunk_ids = [citation.chunk_id for citation in response.citations]
                request_id = response.request_id
                retrieval_trace = response.retrieval_trace or []
                retrieved_chunk_ids = [item.chunk_id for item in retrieval_trace]
            except HTTPException as exc:
                actual_answer = f"Evaluation request failed (HTTP {exc.status_code})."
                actual_abstained = True
                citation_slugs = []
                actual_citation_chunk_ids = []
                request_id = None
                retrieval_trace = []
                retrieved_chunk_ids = []
                run_error = f"model request failed with HTTP {exc.status_code}"

            fixture_applied = seed_known_failure and case["id"] == "bereavement-12-days"
            if fixture_applied:
                actual_answer = "The policy provides 21 days of paid bereavement leave."
                actual_abstained = False

            expected_slug = case.get("expected_document_slug")
            if expected_slug:
                document_id = await session.scalar(
                    select(Document.id).where(
                        Document.tenant_key == "assessment",
                        Document.slug == expected_slug,
                        Document.status == "published",
                    )
                )
                relevant_ids = (
                    list(
                        (
                            await session.scalars(
                                select(DocumentChunk.id)
                                .join(DocumentVersion, DocumentVersion.id == DocumentChunk.document_version_id)
                                .where(
                                    DocumentChunk.document_id == document_id,
                                    DocumentVersion.status == "published",
                                )
                            )
                        ).all()
                    )
                    if document_id
                    else []
                )
            else:
                relevant_ids = []

            score = scoring.score_case(
                expected_abstained=case["expected_abstained"],
                actual_abstained=actual_abstained,
                required_facts=case["required_facts"],
                forbidden_facts=case.get("forbidden_facts", []),
                expected_document_slug=expected_slug,
                actual_answer=actual_answer,
                citation_slugs=citation_slugs,
                relevant_chunk_ids=[str(chunk_id) for chunk_id in relevant_ids],
                retrieved_chunk_ids=retrieved_chunk_ids,
            )
            duration_ms = round((time.perf_counter() - started) * 1000)
            failure_reason = score.failure_reason
            if run_error:
                failure_reason = f"{failure_reason}; {run_error}" if failure_reason else run_error
            if fixture_applied:
                fixture_reason = "seeded evaluator fixture: chatbot output set to 21 days; policy says 12"
                failure_reason = f"{failure_reason}; {fixture_reason}" if failure_reason else fixture_reason
            case_passed = score.passed and not run_error

            cases.append(
                {
                    "case_id": case["id"],
                    "question": case["question"],
                    "expected": case["expected_answer"],
                    "actual": actual_answer,
                    "passed": case_passed,
                    "failure_reason": failure_reason,
                    "retrieved_chunk_ids": retrieved_chunk_ids,
                    "actual_citation_chunk_ids": actual_citation_chunk_ids,
                    "retrieval_precision": score.precision,
                    "retrieval_recall": score.recall,
                    "retrieval_f1": score.f1,
                    "duration_ms": duration_ms,
                }
            )
            session.add(
                EvalRun(
                    run_id=run_id,
                    run_mode=run_mode,
                    request_id=request_id,
                    dataset_version=dataset["version"],
                    case_id=case["id"],
                    question=case["question"],
                    expected_answer=case["expected_answer"],
                    actual_answer=actual_answer,
                    expected_abstained=case["expected_abstained"],
                    actual_abstained=actual_abstained,
                    expected_document_slug=expected_slug,
                    expected_relevant_chunk_ids=[str(chunk_id) for chunk_id in relevant_ids],
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    actual_citation_chunk_ids=actual_citation_chunk_ids,
                    retrieval_precision=score.precision,
                    retrieval_recall=score.recall,
                    retrieval_f1=score.f1,
                    citation_correct=score.citation_correct,
                    answer_correct=score.answer_correct,
                    duration_ms=duration_ms,
                    passed=case_passed,
                    failure_reason=failure_reason,
                    model=settings.llm_model,
                    embedding_model=settings.embedding_model,
                    prompt_version="policy-grounding-v2",
                    chunker_name=settings.chunking_strategy,
                    retrieval_mode=settings.retrieval_mode,
                )
            )
            await session.commit()

    passed_count = sum(bool(case["passed"]) for case in cases)
    score_percent = passed_count / len(cases) * 100
    precision = macro_average([case["retrieval_precision"] for case in cases])
    recall = macro_average([case["retrieval_recall"] for case in cases])
    f1 = macro_average([case["retrieval_f1"] for case in cases])
    report = [
        f"# Chatbot evaluation {run_id}",
        "",
        f"- Dataset: `{dataset['version']}` ({len(cases)} questions)",
        f"- Mode: `{run_mode}`",
        f"- Score: **{passed_count}/{len(cases)} ({score_percent:.0f}%)**",
        f"- Retrieval macro precision@k: {precision:.3f}" if precision is not None else "- Retrieval macro precision@k: n/a",
        f"- Retrieval macro recall@k: {recall:.3f}" if recall is not None else "- Retrieval macro recall@k: n/a",
        f"- Retrieval macro F1@k: {f1:.3f}" if f1 is not None else "- Retrieval macro F1@k: n/a",
        "",
        "| Case | Result | Expected | Actual | Cited chunks | Failure |",
        "|---|---|---|---|---|---|",
    ]
    for case in cases:
        report.append(
            f"| {case['case_id']} | {'PASS' if case['passed'] else 'FAIL'} | "
            f"{case['expected']} | {case['actual']} | {', '.join(case['actual_citation_chunk_ids'])} | "
            f"{case['failure_reason'] or ''} |"
        )
    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIRECTORY / f"{run_id}.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-known-failure",
        action="store_true",
        help="Set the 12-day case's observed answer to 21 days to demonstrate the evaluator failure.",
    )
    args = parser.parse_args()
    asyncio.run(run(args.seed_known_failure))
