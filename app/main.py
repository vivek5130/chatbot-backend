import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.logging import JsonFormatter

settings = get_settings()
handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logging.basicConfig(level=settings.log_level.upper(), handlers=[handler], force=True)

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Grounded answers from the fictional company policy corpus.",
)

app.include_router(api_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    # Browsers preflight multipart uploads and JSON PUT/DELETE operations.
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Request-ID"],
)


@app.get("/health/live", tags=["health"])
def liveness() -> dict[str, str]:
    """Confirm that the API process can serve requests."""
    return {"status": "ok"}
