import asyncio
import logging
import time
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.controllers.chat_controller import process_chat
from app.core.config import Settings, get_settings
from app.db.session import get_session
from app.providers.gemini import GeminiModels
from app.schemas.chat_schema import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_models() -> GeminiModels:
    """Create process-wide LangChain Gemini clients."""
    return GeminiModels(get_settings())


@router.post("", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
    models: GeminiModels = Depends(get_models),
) -> ChatResponse:
    """Answer one question using the published document corpus."""
    started = time.perf_counter()
    try:
        async with asyncio.timeout(settings.request_timeout_seconds):
            result = await process_chat(request, session, settings, models)
            total_ms = round((time.perf_counter() - started) * 1000)
            timings = {**result.stage_timings_ms, "request_overhead": max(0, total_ms - sum(result.stage_timings_ms.values()))}
            logger.info("chat_request_timing", extra={"request_id": result.request_id, "total_ms": total_ms,
                "llm_duration_ms": result.llm_duration_ms, "stage_timings_ms": timings})
            return result.model_copy(update={"duration_ms": total_ms, "stage_timings_ms": timings})
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="The request exceeded its time limit") from exc
