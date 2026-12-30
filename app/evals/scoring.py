"""Deterministic answer and retrieval metrics for the small eval corpus."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CaseScore:
    """Per-question factual, citation, and retrieval evaluation result."""

    answer_correct: bool
    citation_correct: bool
    passed: bool
    precision: float | None
    recall: float | None
    f1: float | None
    failure_reason: str | None


def score_case(
    *,
    expected_abstained: bool,
    actual_abstained: bool,
    required_facts: list[str],
    forbidden_facts: list[str],
    expected_document_slug: str | None,
    actual_answer: str,
    citation_slugs: list[str],
    relevant_chunk_ids: list[str],
    retrieved_chunk_ids: list[str],
) -> CaseScore:
    """Score one answer with exact key facts and chunk-level relevance labels."""
    answer = actual_answer.casefold()
    missing_facts = [fact for fact in required_facts if fact.casefold() not in answer]
    present_forbidden = [fact for fact in forbidden_facts if fact.casefold() in answer]
    answer_correct = (
        expected_abstained == actual_abstained
        and not missing_facts
        and not present_forbidden
    )
    citation_correct = (
        not citation_slugs
        if expected_abstained
        else expected_document_slug in citation_slugs
    )

    precision = recall = f1 = None
    evidence_found = True
    if relevant_chunk_ids:
        relevant = set(relevant_chunk_ids)
        retrieved = set(retrieved_chunk_ids)
        true_positives = len(relevant & retrieved)
        precision = true_positives / len(retrieved) if retrieved else 0.0
        recall = true_positives / len(relevant)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        evidence_found = true_positives > 0

    reasons: list[str] = []
    if expected_abstained != actual_abstained:
        reasons.append(f"abstention expected {expected_abstained}, got {actual_abstained}")
    if missing_facts:
        reasons.append("missing required facts: " + ", ".join(missing_facts))
    if present_forbidden:
        reasons.append("included forbidden facts: " + ", ".join(present_forbidden))
    if not citation_correct:
        reasons.append(f"citation did not point to {expected_document_slug or 'no document'}")
    if not evidence_found:
        reasons.append("no relevant document chunk was retrieved")
    return CaseScore(
        answer_correct=answer_correct,
        citation_correct=citation_correct,
        passed=not reasons,
        precision=precision,
        recall=recall,
        f1=f1,
        failure_reason="; ".join(reasons) if reasons else None,
    )
