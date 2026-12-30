"""Supabase pgvector retrieval with optional lexical rank fusion."""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.models import Document, DocumentChunk, DocumentVersion


@dataclass(frozen=True)
class RetrievedChunk:
    """A source chunk plus scores used to rank it for one question."""

    chunk_id: UUID
    document_id: UUID
    document_version_id: UUID
    document_slug: str
    document_title: str
    version_label: str
    ordinal: int
    section: str | None
    content: str
    content_hash: str
    similarity: float
    lexical_score: float
    rank: int = 0

    def trace(self, included: bool = True) -> dict[str, object]:
        """Build the safe JSON trace item persisted for the model call."""
        return {
            "chunk_id": str(self.chunk_id),
            "document_id": str(self.document_id),
            "document_version_id": str(self.document_version_id),
            "document_slug": self.document_slug,
            "document_title": self.document_title,
            "version": self.version_label,
            "ordinal": self.ordinal,
            "content_hash": self.content_hash,
            "section": self.section,
            "rank": self.rank,
            "similarity": round(self.similarity, 6),
            "lexical_score": round(self.lexical_score, 6),
            "included_in_context": included,
        }


class PolicyRetriever:
    """Search published document chunks and preserve evidence metadata."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def search(
        self,
        session: AsyncSession,
        question: str,
        query_embedding: list[float],
    ) -> list[RetrievedChunk]:
        """Return top-k active evidence using vector or simple hybrid ranking."""
        distance = DocumentChunk.embedding.cosine_distance(query_embedding)
        similarity = (1.0 - distance).label("similarity")
        lexical = func.ts_rank_cd(
            func.to_tsvector("english", DocumentChunk.content),
            func.plainto_tsquery("english", question),
        ).label("lexical_score")
        statement = (
            select(
                DocumentChunk,
                Document,
                DocumentVersion,
                similarity,
                lexical,
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .join(DocumentVersion, DocumentVersion.id == DocumentChunk.document_version_id)
            .where(Document.status == "published", DocumentVersion.status == "published")
            .order_by(distance)
            .limit(max(self.settings.retrieval_top_k * 4, self.settings.retrieval_top_k))
        )
        rows = (await session.execute(statement)).all()
        candidates: list[RetrievedChunk] = []
        for chunk, document, version, vector_score, lexical_score in rows:
            score = float(vector_score or 0.0)
            lexical_value = float(lexical_score or 0.0)
            if score < self.settings.retrieval_min_similarity:
                continue
            candidates.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=document.id,
                    document_version_id=version.id,
                    document_slug=document.slug,
                    document_title=document.title,
                    version_label=version.version_label,
                    ordinal=chunk.ordinal,
                    section=chunk.section,
                    content=chunk.content,
                    content_hash=chunk.content_hash,
                    similarity=score,
                    lexical_score=lexical_value,
                )
            )

        if self.settings.retrieval_mode == "hybrid":
            candidates.sort(
                key=lambda item: 0.8 * item.similarity
                + 0.2 * (item.lexical_score / (1.0 + item.lexical_score)),
                reverse=True,
            )
        else:
            candidates.sort(key=lambda item: item.similarity, reverse=True)
        return [
            RetrievedChunk(**{**candidate.__dict__, "rank": index})
            for index, candidate in enumerate(candidates[: self.settings.retrieval_top_k], start=1)
        ]
