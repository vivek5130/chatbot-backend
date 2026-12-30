"""Async SQLAlchemy engine and request-scoped session dependency."""

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import get_settings

settings = get_settings()
database_url = settings.sqlalchemy_database_url
engine = (
    create_async_engine(
        database_url,
        pool_size=settings.database_pool_size,
        max_overflow=settings.database_max_overflow,
        pool_timeout=settings.database_timeout_seconds,
        pool_pre_ping=True,
        # Supabase transaction poolers do not preserve server prepared statements.
        connect_args={
            "timeout": settings.database_timeout_seconds,
            "statement_cache_size": 0,
            "prepared_statement_cache_size": 0,
        },
    )
    if database_url
    else None
)
session_factory = async_sessionmaker(engine, expire_on_commit=False) if engine else None


async def get_session() -> AsyncIterator[AsyncSession]:
    """Yield one database session, failing clearly when DB config is absent."""
    if session_factory is None:
        raise RuntimeError("Set SUPABASE_DB_URL or POLICY_BOT_DATABASE_URL")
    async with session_factory() as session:
        yield session
