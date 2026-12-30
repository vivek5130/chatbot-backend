"""Inspect recent model-run status and chunk trace without exposing prompts."""

import argparse
import asyncio

from sqlalchemy import select

from app.db.models import LLMRun
from app.db.session import session_factory


async def inspect_recent(limit: int) -> None:
    """Print provider status, timing, usage, and chunk identifiers only."""
    if session_factory is None:
        raise RuntimeError("Set SUPABASE_DB_URL before inspecting model runs")
    async with session_factory() as session:
        runs = list(
            (
                await session.scalars(
                    select(LLMRun).order_by(LLMRun.created_at.desc()).limit(limit)
                )
            ).all()
        )
    for run in runs:
        print(
            {
                "request_id": run.request_id,
                "status": run.status,
                "model": run.model,
                "duration_ms": run.duration_ms,
                "input_tokens": run.input_tokens,
                "output_tokens": run.output_tokens,
                "error_code": run.error_code,
                "cited_chunk_ids": run.cited_chunk_ids,
                "context_chunks": [
                    {
                        "chunk_id": item.get("chunk_id"),
                        "document_slug": item.get("document_slug"),
                        "rank": item.get("rank"),
                        "similarity": item.get("similarity"),
                        "lexical_score": item.get("lexical_score"),
                        "included": item.get("included_in_context"),
                    }
                    for item in run.context_chunks
                ],
            }
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10)
    asyncio.run(inspect_recent(parser.parse_args().limit))
