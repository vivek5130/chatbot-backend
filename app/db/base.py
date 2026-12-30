"""SQLAlchemy declarative base for application tables."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base metadata consumed by Alembic and the async database layer."""

