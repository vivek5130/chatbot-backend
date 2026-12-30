from fastapi import APIRouter
from app.api.v1.routes import admin, chat, health

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(chat.router)
api_router.include_router(admin.router)
api_router.include_router(health.router)
