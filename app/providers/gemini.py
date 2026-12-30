"""LangChain adapters configured for the Gemini chat and embedding models."""

import time
import math
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.core.config import Settings
from app.schemas.chat_schema import ModelAnswer


@dataclass(frozen=True)
class GroundedGeneration:
    """Validated answer plus usage and latency from one Gemini call."""

    answer: ModelAnswer
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    tokens_estimated: bool
    duration_ms: int


class GeminiModels:
    """Provide LangChain chat and embedding models with shared configuration."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
        embedding_key = (
            settings.embedding_api_key.get_secret_value()
            if settings.embedding_api_key
            else api_key
        )
        self.chat = ChatGoogleGenerativeAI(
            model=settings.llm_model,
            api_key=api_key,
            temperature=0.1,
            max_tokens=600,
            request_timeout=settings.llm_timeout_seconds,
            retries=0,
        )
        self.document_embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=embedding_key,
            task_type="RETRIEVAL_DOCUMENT",
            request_options={"timeout": settings.embedding_timeout_seconds},
        )
        self.query_embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=embedding_key,
            task_type="RETRIEVAL_QUERY",
            request_options={"timeout": settings.embedding_timeout_seconds},
        )

    async def generate(self, system_prompt: str, user_prompt: str) -> GroundedGeneration:
        """Call Gemini with LangChain structured output and capture usage."""
        model = self.chat.with_structured_output(ModelAnswer, include_raw=True)
        started = time.perf_counter()
        result: dict[str, Any] = await model.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        duration_ms = round((time.perf_counter() - started) * 1000)
        if result.get("parsing_error"):
            raise ValueError("Gemini response did not match the required answer schema")
        answer = result.get("parsed")
        if not isinstance(answer, ModelAnswer):
            raise ValueError("Gemini returned no structured answer")
        raw_message = result.get("raw")
        usage = getattr(raw_message, "usage_metadata", None) or {}
        estimated_input = usage.get("input_tokens") is None
        estimated_output = usage.get("output_tokens") is None
        input_tokens = usage.get("input_tokens") or max(1, math.ceil((len(system_prompt) + len(user_prompt)) / 4))
        output_text = answer.answer + " " + " ".join(answer.cited_chunk_ids)
        output_tokens = usage.get("output_tokens") or max(1, math.ceil(len(output_text) / 4))
        return GroundedGeneration(
            answer=answer,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=usage.get("total_tokens") or input_tokens + output_tokens,
            tokens_estimated=estimated_input or estimated_output,
            duration_ms=duration_ms,
        )

    async def embed_query(self, text: str) -> list[float]:
        """Embed a user query with the retrieval-query task type."""
        return await self.query_embeddings.aembed_query(text)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple indexed chunks with the retrieval-document task type."""
        return await self.document_embeddings.aembed_documents(texts)

