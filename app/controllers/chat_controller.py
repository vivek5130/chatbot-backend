"""HTTP-facing chat orchestration."""

import uuid
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.models import Conversation, Message
from app.providers.gemini import GeminiModels
from app.schemas.chat_schema import ChatRequest, ChatResponse
from app.services.chat_graph import run_chat_graph


async def process_chat(
    request: ChatRequest,
    session: AsyncSession,
    settings: Settings,
    models: GeminiModels,
) -> ChatResponse:
    """Persist the user turn and invoke the grounded LangGraph workflow."""
    conversation_id = request.conversation_id
    if conversation_id is None:
        conversation = Conversation(tenant_key="assessment")
        session.add(conversation)
        await session.flush()
        conversation_id = conversation.id
    else:
        conversation = await session.get(Conversation, conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")

    request_id = str(uuid.uuid4())
    user_message = Message(
        conversation_id=conversation_id,
        role="user",
        content=request.message,
        request_id=request_id,
    )
    session.add(user_message)
    await session.commit()
    await session.refresh(user_message)

    try:
        return await run_chat_graph(
            session=session,
            settings=settings,
            models=models,
            question=request.message,
            request_id=request_id,
            conversation_id=conversation_id,
            user_message_id=user_message.id,
        )
    except Exception as exc:
        await session.rollback()
        raise HTTPException(
            status_code=503,
            detail="The AI assistant is temporarily unavailable. Please try again.",
        ) from exc
