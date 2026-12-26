"""PostgreSQL + pgvector persistence layer.

Uses plain parameterized SQL via psycopg v3 (no ORM) so every query—especially
the pgvector `<=>` cosine-distance search—is transparent and interview-ready.
"""

from contextlib import contextmanager
import logging
import time
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row

from app.config import settings

logger = logging.getLogger(__name__)


def format_vector(values: list[float]) -> str:
    """Serialize a Python float list into pgvector's textual literal format: '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{v:.8f}" for v in values) + "]"


@contextmanager
def get_connection() -> Iterator[psycopg.Connection[dict[str, Any]]]:
    """Open a short-lived PostgreSQL connection returning rows as dictionaries."""
    conn = psycopg.connect(settings.database_url, row_factory=dict_row, connect_timeout=5)
    try:
        yield conn
    finally:
        conn.close()


def init_db(max_retries: int = 10, retry_delay: float = 1.5) -> None:
    """Enable the pgvector extension and create tables if they do not already exist.

    Retries briefly on startup so the app tolerates Postgres still warming up.
    """
    dim = settings.embedding_dim
    schema_sql = f"""
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE IF NOT EXISTS documents (
        id          BIGSERIAL PRIMARY KEY,
        filename    TEXT NOT NULL,
        page_count  INTEGER NOT NULL,
        chunk_count INTEGER NOT NULL,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE TABLE IF NOT EXISTS chunks (
        id          BIGSERIAL PRIMARY KEY,
        document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        page_number INTEGER NOT NULL,
        chunk_index INTEGER NOT NULL,
        content     TEXT NOT NULL,
        embedding   vector({dim}) NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_chunks_document_id
        ON chunks(document_id);
    """

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(schema_sql)
                conn.commit()
            logger.info("Database initialized (pgvector enabled, vector dim=%d).", dim)
            return
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Database init attempt %d/%d failed: %s", attempt, max_retries, exc
            )
            if attempt < max_retries:
                time.sleep(retry_delay)

    raise RuntimeError(f"Could not initialize PostgreSQL database: {last_error}")


def check_health() -> dict[str, Any]:
    """Return database connectivity, pgvector extension status, and basic counts."""
    status: dict[str, Any] = {
        "db_ok": False,
        "pgvector_ok": False,
        "pgvector_version": None,
        "document_count": 0,
        "chunk_count": 0,
    }
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                status["db_ok"] = True

                cur.execute(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
                )
                row = cur.fetchone()
                if row:
                    status["pgvector_ok"] = True
                    status["pgvector_version"] = row["extversion"]

                cur.execute("SELECT COUNT(*) AS count FROM documents;")
                status["document_count"] = int(cur.fetchone()["count"])

                cur.execute("SELECT COUNT(*) AS count FROM chunks;")
                status["chunk_count"] = int(cur.fetchone()["count"])
    except Exception as exc:
        logger.warning("Health check DB error: %s", exc)
    return status


def insert_document_with_chunks(
    filename: str,
    page_count: int,
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> dict[str, Any]:
    """Atomically store a document row and all of its embedded chunks."""
    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks must match number of embeddings.")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (filename, page_count, chunk_count)
                VALUES (%s, %s, %s)
                RETURNING id, filename, page_count, chunk_count, created_at;
                """,
                (filename, page_count, len(chunks)),
            )
            doc = dict(cur.fetchone())

            chunk_rows = [
                (
                    doc["id"],
                    chunk["page_number"],
                    chunk["chunk_index"],
                    chunk["content"],
                    format_vector(embedding),
                )
                for chunk, embedding in zip(chunks, embeddings)
            ]

            cur.executemany(
                """
                INSERT INTO chunks (document_id, page_number, chunk_index, content, embedding)
                VALUES (%s, %s, %s, %s, %s::vector);
                """,
                chunk_rows,
            )
        conn.commit()

    doc["created_at"] = doc["created_at"].isoformat()
    return doc


def list_documents() -> list[dict[str, Any]]:
    """Return all indexed documents ordered newest first."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, filename, page_count, chunk_count, created_at
                FROM documents
                ORDER BY created_at DESC, id DESC;
                """
            )
            rows = cur.fetchall()

    results = []
    for row in rows:
        item = dict(row)
        item["created_at"] = item["created_at"].isoformat()
        results.append(item)
    return results


def search_similar_chunks(
    query_embedding: list[float],
    top_k: int = 4,
    document_id: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the top-k closest chunks using pgvector cosine distance (`<=>`).

    pgvector's `<=>` operator returns cosine distance (0 = identical, 2 = opposite),
    so `1 - distance` gives cosine similarity in [-1, 1].
    """
    vec_literal = format_vector(query_embedding)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    c.id,
                    c.document_id,
                    d.filename,
                    c.page_number,
                    c.chunk_index,
                    c.content,
                    ROUND((1 - (c.embedding <=> %s::vector))::numeric, 4) AS similarity
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE (%s::bigint IS NULL OR c.document_id = %s::bigint)
                ORDER BY c.embedding <=> %s::vector ASC
                LIMIT %s;
                """,
                (vec_literal, document_id, document_id, vec_literal, top_k),
            )
            rows = cur.fetchall()

    return [
        {
            "id": row["id"],
            "document_id": row["document_id"],
            "filename": row["filename"],
            "page_number": row["page_number"],
            "chunk_index": row["chunk_index"],
            "content": row["content"],
            "similarity": float(row["similarity"]),
        }
        for row in rows
    ]
