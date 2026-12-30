"""LangChain-backed strategy factory for reproducible document chunking."""

from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_experimental.text_splitter import SemanticChunker

from app.core.config import Settings


def split_document(
    text: str,
    metadata: dict[str, Any],
    settings: Settings,
    embeddings: Any,
) -> list[Document]:
    """Split source text using a configured LangChain splitter.

    Recursive splitting is the default. Fixed splitting uses LangChain's
    character splitter. Semantic splitting uses LangChain Experimental's
    embedding-based splitter and then applies a recursive maximum-size pass.
    """
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "heading_1"), ("##", "heading_2")],
        strip_headers=False,
    )
    source_documents = header_splitter.split_text(text)
    source_documents = [
        Document(page_content=doc.page_content, metadata={**metadata, **doc.metadata})
        for doc in source_documents
    ] or [Document(page_content=text, metadata=metadata)]

    if settings.chunking_strategy == "fixed":
        splitter = CharacterTextSplitter(
            separator=" ",
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            strip_whitespace=True,
        )
        return splitter.split_documents(source_documents)

    if settings.chunking_strategy == "semantic":
        semantic_splitter = SemanticChunker(
            embeddings,
            breakpoint_threshold_type=settings.semantic_breakpoint_type,
            breakpoint_threshold_amount=settings.semantic_breakpoint_amount,
            min_chunk_size=max(100, settings.chunk_size // 4),
        )
        semantic_documents = semantic_splitter.split_documents(source_documents)
        size_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            add_start_index=True,
        )
        return size_splitter.split_documents(semantic_documents)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(source_documents)


def chunker_metadata(settings: Settings) -> dict[str, Any]:
    """Describe the selected splitter configuration for future re-indexing."""
    return {
        "strategy": settings.chunking_strategy,
        "size": settings.chunk_size,
        "overlap": settings.chunk_overlap,
        "semantic_breakpoint_type": settings.semantic_breakpoint_type,
        "semantic_breakpoint_amount": settings.semantic_breakpoint_amount,
    }
