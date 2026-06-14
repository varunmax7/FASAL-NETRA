"""
SQLAlchemy async session factory.

In production  : DATABASE_URL = postgresql+asyncpg://fasal:netra2024@localhost/fasal_netra
In tests        : DATABASE_URL = sqlite+aiosqlite:///./test.db  (set via env)
"""
from __future__ import annotations

import os
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://fasal:netra2024@localhost/fasal_netra",
)

# For tests we swap to a sync SQLite URL (via env var TEST_DATABASE_URL)
_TEST_URL: str | None = os.getenv("TEST_DATABASE_URL")
_effective_url = _TEST_URL or DATABASE_URL

engine = create_async_engine(
    _effective_url,
    echo=False,
    pool_pre_ping=True,
    # SQLite needs connect_args; skip for postgres
    connect_args={"check_same_thread": False} if "sqlite" in _effective_url else {},
)

AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session


async def create_tables() -> None:
    """Create all tables (used in tests and dev)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def drop_tables() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
