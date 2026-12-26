"""FastAPI entrypoint for DocLens RAG.

Exposes a minimal, self-documenting REST API and serves the single-page UI:
  - GET  /            -> web UI
  - GET  /health      -> DB, pgvector, and GEMINI_API_KEY status
  - POST /upload      -> ingest and index a PDF document
  - GET  /documents   -> list indexed documents
  - POST /ask         -> retrieve top-4 chunks and generate a grounded answer
  - GET  /favicon.ico -> minimal inline SVG favicon (avoids browser 404 errors)
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.db import check_health, init_db, list_documents
from app.rag import GeminiNotConfiguredError, ask_question, ingest_pdf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"

FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">
  <rect width="32" height="32" rx="8" fill="#0F766E"/>
  <circle cx="14.5" cy="14.5" r="6" fill="none" stroke="#FFFFFF" stroke-width="2.5"/>
  <line x1="19" y1="19" x2="24" y2="24" stroke="#FFFFFF" stroke-width="2.5" stroke-linecap="round"/>
</svg>"""


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure pgvector and schema tables exist before serving requests."""
    init_db()
    yield


app = FastAPI(
    title="DocLens RAG",
    description="Minimal, grounded PDF Q&A powered by FastAPI, PostgreSQL pgvector, and Google Gemini.",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    """Request payload for POST /ask."""

    question: str = Field(..., min_length=1, max_length=1000)
    document_id: int | None = Field(
        default=None,
        description="Optional document ID to restrict retrieval to a single PDF.",
    )


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    """Serve the single-page DocLens RAG interface."""
    return FileResponse(INDEX_HTML)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Serve a crisp inline SVG favicon so browsers never log a 404."""
    return Response(content=FAVICON_SVG, media_type="image/svg+xml")


@app.get("/health")
def health() -> dict:
    """Report overall service health, pgvector availability, and Gemini configuration."""
    db_status = check_health()
    return {
        "status": "ok" if db_status["db_ok"] and db_status["pgvector_ok"] else "degraded",
        "db_ok": db_status["db_ok"],
        "pgvector_ok": db_status["pgvector_ok"],
        "pgvector_version": db_status["pgvector_version"],
        "gemini_configured": settings.gemini_configured,
        "embedding_model": settings.embedding_model,
        "generation_model": settings.generation_model,
        "embedding_dim": settings.embedding_dim,
        "document_count": db_status["document_count"],
        "chunk_count": db_status["chunk_count"],
    }


@app.get("/documents")
def get_documents() -> dict:
    """Return all indexed PDF documents."""
    return {"documents": list_documents()}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Validate, parse, chunk, embed, and store an uploaded PDF file."""
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF (.pdf) files are supported.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.max_upload_mb} MB upload limit.",
        )

    try:
        document = ingest_pdf(filename=filename, file_bytes=file_bytes)
    except GeminiNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to ingest PDF '%s'", filename)
        raise HTTPException(
            status_code=500, detail=f"Failed to process PDF: {exc}"
        ) from exc

    return {"document": document}


@app.post("/ask")
def ask(payload: AskRequest) -> dict:
    """Retrieve top-4 matching chunks and generate a strictly grounded answer."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        return ask_question(
            question=question,
            top_k=settings.top_k,
            document_id=payload.document_id,
        )
    except GeminiNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to answer question")
        raise HTTPException(
            status_code=500, detail=f"Failed to generate answer: {exc}"
        ) from exc
