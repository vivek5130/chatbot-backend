"""Request and response contracts for policy chat."""

from pydantic import BaseModel, ConfigDict, Field
from uuid import UUID
from typing import Literal


class ChatRequest(BaseModel):
    """A user question, optionally attached to an existing conversation."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    message: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = None


class Citation(BaseModel):
    """A policy section that supports an answer."""

    policy: str
    section: str
    version: str
    document_id: str
    document_slug: str
    chunk_id: str


class ModelAnswer(BaseModel):
    """Structured response returned by the grounded answer model."""

    answer: str = Field(min_length=1, max_length=2000)
    abstained: bool = False
    cited_chunk_ids: list[str] = Field(default_factory=list)
    response_kind: Literal["policy_answer", "assistant_intro", "out_of_scope", "policy_unavailable"] = "policy_answer"


class RetrievalTraceItem(BaseModel):
    """Safe retrieval metadata for debugging and evaluation."""

    chunk_id: str
    document_id: str
    document_version_id: str
    document_slug: str
    document_title: str
    version: str
    section: str | None = None
    rank: int = Field(ge=1)
    similarity: float | None = Field(default=None, ge=0, le=1)
    lexical_score: float | None = Field(default=None, ge=0)
    included_in_context: bool


class ChatResponse(BaseModel):
    """Grounded answer and optional source/debug metadata."""

    request_id: str
    conversation_id: str
    answer: str
    abstained: bool
    citations: list[Citation] = Field(default_factory=list)
    retrieval_trace: list[RetrievalTraceItem] | None = None
    duration_ms: int | None = None
    llm_duration_ms: int | None = None
    stage_timings_ms: dict[str, int] = Field(default_factory=dict)
    response_kind: Literal["policy_answer", "assistant_intro", "out_of_scope", "policy_unavailable"] = "policy_answer"
    escalation_available: bool = False
