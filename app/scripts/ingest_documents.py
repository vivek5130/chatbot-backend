"""Chunk and embed the reviewed fictional policy corpus into Supabase."""

import asyncio
import hashlib
import json
import logging
from pathlib import Path

from sqlalchemy import select, update

from app.core.config import get_settings
from app.db.models import Document, DocumentChunk, DocumentVersion
from app.db.session import session_factory
from app.providers.gemini import GeminiModels
from app.services.chunking import chunker_metadata, split_document
from app.services.document_security import document_security_config, inspect_document_text

POLICY_DIRECTORY = Path(__file__).parents[1] / "data" / "policies"
logger = logging.getLogger(__name__)


def document_title(markdown: str, fallback: str) -> str:
    """Read the first Markdown H1 as title, falling back to the filename."""
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line.removeprefix("# ").strip()
    return fallback.replace("-", " ").title()


async def ingest() -> None:
    """Create one immutable document version and its embedded chunks per file."""
    if session_factory is None:
        raise RuntimeError("Set SUPABASE_DB_URL before ingesting documents")
    settings = get_settings()
    models = GeminiModels(settings)
    async with session_factory() as session:
        for path in sorted(POLICY_DIRECTORY.glob("*.md")):
            source_text = path.read_text(encoding="utf-8")
            content_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
            slug = path.stem.replace("_", "-")
            index_config = {
                **chunker_metadata(settings),
                "embedding_model": settings.embedding_model,
                "embedding_dimensions": settings.embedding_dimensions,
                "document_security": document_security_config(settings),
            }
            index_fingerprint = hashlib.sha256(
                (content_hash + json.dumps(index_config, sort_keys=True)).encode("utf-8")
            ).hexdigest()
            version_label = index_fingerprint[:16]

            document = await session.scalar(
                select(Document).where(
                    Document.tenant_key == "assessment",
                    Document.slug == slug,
                )
            )
            if document is None:
                document = Document(
                    tenant_key="assessment",
                    slug=slug,
                    title=document_title(source_text, slug),
                    document_type="policy",
                    status="published",
                )
                session.add(document)
                await session.flush()

            existing_version = await session.scalar(
                select(DocumentVersion).where(
                    DocumentVersion.document_id == document.id,
                    DocumentVersion.version_label == version_label,
                )
            )
            if existing_version is not None:
                print(f"skip {slug}: content already indexed")
                continue

            await session.execute(
                update(DocumentVersion)
                .where(DocumentVersion.document_id == document.id, DocumentVersion.status == "published")
                .values(status="archived")
            )
            version = DocumentVersion(
                document_id=document.id,
                version_label=version_label,
                status="published",
                source_text=source_text,
                content_hash=content_hash,
                security_findings=[],
            )
            session.add(version)
            await session.flush()

            source_metadata = {"document_slug": slug, "document_title": document.title}
            indexed_text, findings = inspect_document_text(
                source_text,
                settings.document_injection_regexes,
                enabled=settings.document_injection_scan_enabled,
            )
            version.security_findings = findings
            chunks = split_document(
                indexed_text,
                metadata=source_metadata,
                settings=settings,
                embeddings=models.document_embeddings,
            )
            vectors = await models.embed_documents([chunk.page_content for chunk in chunks])
            for ordinal, (chunk, embedding) in enumerate(zip(chunks, vectors, strict=True)):
                chunk_hash = hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest()
                section = chunk.metadata.get("heading_2") or chunk.metadata.get("heading_1")
                session.add(
                    DocumentChunk(
                        document_id=document.id,
                        document_version_id=version.id,
                        ordinal=ordinal,
                        section=section,
                        content=chunk.page_content,
                        content_hash=chunk_hash,
                        embedding=embedding,
                        embedding_model=settings.embedding_model,
                        chunker_name=settings.chunking_strategy,
                        chunker_config=index_config,
                    )
                )
            await session.commit()
            print(f"indexed {slug}: {len(chunks)} chunks")
            if findings:
                logger.warning(
                    "document_security_findings",
                    extra={"document_id": str(document.id), "finding_codes": [item["code"] for item in findings]},
                )


if __name__ == "__main__":
    asyncio.run(ingest())
