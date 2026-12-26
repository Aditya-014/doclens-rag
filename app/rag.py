"""Core RAG pipeline: PDF parsing, chunking, embeddings, retrieval, and grounded QA.

Every stage is implemented as a small, pure function where possible so it is
easy to trace, unit-test, evaluate independently, and explain in an interview.
"""

import io
import math
import re
from typing import Any

from google import genai
from google.genai import types
from pypdf import PdfReader

from app.config import settings
from app.db import insert_document_with_chunks, search_similar_chunks

FALLBACK_ANSWER = "I could not find this information in the uploaded document."
EMBED_BATCH_SIZE = 50

SYSTEM_INSTRUCTION = f"""You are DocLens RAG, a precise document question-answering assistant.

Strict grounding rules:
1. Answer ONLY using facts explicitly stated in the provided CONTEXT excerpts.
2. Do NOT use outside knowledge, assumptions, or extrapolation.
3. Cite every factual claim inline with its exact page number using the format [p. X] (for example: [p. 2]). When citing multiple pages, write [p. 2] [p. 5].
4. Keep the answer concise, clear, and directly focused on the user's question.
5. If the provided CONTEXT does not contain enough information to answer the question, respond with this exact sentence and nothing else:
{FALLBACK_ANSWER}
"""


class GeminiNotConfiguredError(RuntimeError):
    """Raised when an AI operation is attempted without a valid GEMINI_API_KEY."""


def _get_genai_client() -> genai.Client:
    """Instantiate the official Google GenAI SDK client."""
    if not settings.gemini_configured:
        raise GeminiNotConfiguredError(
            "GEMINI_API_KEY is not configured. Set it in your .env file and restart the app."
        )
    return genai.Client(api_key=settings.gemini_api_key)


def _normalize_vector(values: list[float]) -> list[float]:
    """L2-normalize an embedding vector.

    Required for best quality when truncating `gemini-embedding-001` via
    Matryoshka `output_dimensionality` below its default 3072 dimensions.
    """
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        return values
    return [v / norm for v in values]


def extract_pdf_pages(file_bytes: bytes) -> tuple[int, list[tuple[int, str]]]:
    """Extract text page by page from raw PDF bytes, preserving 1-based page numbers.

    Returns `(total_page_count, [(page_number, cleaned_text), ...])`.
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    total_pages = len(reader.pages)
    pages: list[tuple[int, str]] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        # Collapse excessive whitespace while preserving paragraph intent.
        cleaned = re.sub(r"[ \t]+", " ", raw_text)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        if cleaned:
            pages.append((page_num, cleaned))

    return total_pages, pages


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict[str, Any]]:
    """Split page text into overlapping ~500-char chunks with ~100-char overlap.

    Chunking happens *per page* so every chunk retains a single unambiguous
    `page_number` for accurate `[p. X]` inline citations.
    """
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    chunks: list[dict[str, Any]] = []
    chunk_index = 0

    for page_number, text in pages:
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + size, text_len)

            # Prefer ending on a whitespace boundary so words aren't sliced mid-token.
            if end < text_len:
                boundary = text.rfind(" ", start + int(size * 0.6), end)
                if boundary != -1:
                    end = boundary

            snippet = text[start:end].strip()
            if snippet:
                chunks.append(
                    {
                        "page_number": page_number,
                        "chunk_index": chunk_index,
                        "content": snippet,
                    }
                )
                chunk_index += 1

            if end >= text_len:
                break

            # Step forward by (chunk length - overlap), guaranteeing forward progress.
            next_start = max(end - overlap, start + 1)
            if next_start < text_len:
                # Advance past a partial word at the overlap start when reasonable.
                space_after = text.find(" ", next_start, min(next_start + 30, text_len))
                if space_after != -1 and space_after < end:
                    next_start = space_after + 1
            start = next_start

    return chunks


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Generate normalized Gemini embeddings in batches for a list of strings."""
    if not texts:
        return []

    client = _get_genai_client()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=settings.embedding_dim,
            ),
        )
        for item in response.embeddings:
            all_embeddings.append(_normalize_vector(list(item.values)))

    return all_embeddings


def ingest_pdf(filename: str, file_bytes: bytes) -> dict[str, Any]:
    """Full ingestion pipeline: parse PDF -> chunk -> embed -> store in pgvector."""
    total_pages, pages = extract_pdf_pages(file_bytes)
    if not pages:
        raise ValueError(
            "No extractable text found in this PDF. Scanned image-only PDFs require OCR."
        )

    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError("PDF text could not be split into indexable chunks.")

    texts = [chunk["content"] for chunk in chunks]
    embeddings = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
    return insert_document_with_chunks(
        filename=filename,
        page_count=total_pages,
        chunks=chunks,
        embeddings=embeddings,
    )


def retrieve_chunks(
    question: str,
    top_k: int | None = None,
    document_id: int | None = None,
) -> list[dict[str, Any]]:
    """Embed the user query and fetch the top-k most similar chunks from pgvector."""
    k = top_k if top_k is not None else settings.top_k
    query_embedding = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
    return search_similar_chunks(
        query_embedding=query_embedding,
        top_k=k,
        document_id=document_id,
    )


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into clearly delimited, citation-ready context blocks."""
    blocks = []
    for chunk in chunks:
        header = (
            f"[Source: {chunk['filename']} | p. {chunk['page_number']} "
            f"| Chunk {chunk['chunk_index']}]"
        )
        blocks.append(f"{header}\n{chunk['content']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(question: str, chunks: list[dict[str, Any]]) -> str:
    """Generate a strictly grounded answer with inline [p. X] citations."""
    if not chunks:
        return FALLBACK_ANSWER

    client = _get_genai_client()
    context_text = format_context(chunks)
    user_prompt = (
        f"CONTEXT:\n{context_text}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Answer using only the CONTEXT above and cite page numbers as [p. X]."
    )

    response = client.models.generate_content(
        model=settings.generation_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
        ),
    )

    answer = (response.text or "").strip()
    return answer if answer else FALLBACK_ANSWER


def ask_question(
    question: str,
    top_k: int | None = None,
    document_id: int | None = None,
) -> dict[str, Any]:
    """End-to-end query pipeline: retrieve top-k chunks and synthesize grounded answer."""
    chunks = retrieve_chunks(question=question, top_k=top_k, document_id=document_id)
    answer = generate_answer(question=question, chunks=chunks)
    return {
        "question": question,
        "answer": answer,
        "grounded_fallback": answer.strip() == FALLBACK_ANSWER,
        "chunks": chunks,
    }
