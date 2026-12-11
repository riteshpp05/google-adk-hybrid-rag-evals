import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger(__name__)


async def _configure_connection(conn: AsyncConnection) -> None:
    """Register pgvector codecs, statement timeout, and dict row factory per connection."""
    await register_vector_async(conn)
    await conn.execute("SET statement_timeout = 15000")
    await conn.commit()
    conn.row_factory = dict_row


class DatabasePool:
    """Async PostgreSQL connection pool manager with pgvector support."""

    def __init__(self, dsn: str, min_size: int = 2, max_size: int = 10) -> None:
        self._dsn = dsn
        self._min_size = min_size
        self._max_size = max_size
        self._pool: AsyncConnectionPool | None = None

    async def open(self) -> None:
        if self._pool is not None:
            return
        self._pool = AsyncConnectionPool(
            conninfo=self._dsn,
            min_size=self._min_size,
            max_size=self._max_size,
            timeout=10.0,
            open=False,
            configure=_configure_connection,
        )
        await self._pool.open(wait=True)
        logger.info("PostgreSQL async connection pool opened")

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            logger.info("PostgreSQL async connection pool closed")

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[AsyncConnection]:
        if self._pool is None:
            raise RuntimeError("DatabasePool is not open; call open() during startup.")
        async with self._pool.connection() as conn:
            yield conn

    async def healthcheck(self) -> dict[str, bool]:
        """Verify database connectivity and pgvector extension presence."""
        async with self.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') AS has_vector"
            )
            row = await cur.fetchone()
            has_vector = bool(row["has_vector"]) if row else False
        return {"connected": True, "pgvector": has_vector}
