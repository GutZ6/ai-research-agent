from contextlib import contextmanager
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool
from app.config import settings

_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            conninfo=settings.database_url,
            max_size=10,
            kwargs={"autocommit": True},
        )
    return _pool


def init_checkpointer() -> PostgresSaver:
    pool = get_pool()
    saver = PostgresSaver(pool)
    saver.setup()
    return saver


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def get_checkpointer():
    pool = get_pool()
    yield PostgresSaver(pool)