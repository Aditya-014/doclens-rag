# DocLens RAG

**Live Demo:** [https://doclens-rag-production.up.railway.app](https://doclens-rag-production.up.railway.app)

A minimal, interview-ready **Chat with Your Documents** (RAG) web app built with **FastAPI**, **PostgreSQL 16 + pgvector**, **Google Gemini (`google-genai`)**, and **Docker**.

Every module is intentionally small, cleanly commented, and free of heavy frameworks (no LangChain, Redis, Celery, or auth boilerplate) so you can walk through every line of code in a technical interview.

---

## Architecture

```text
+---------------------+        HTTP (JSON / Multipart)        +------------------------+
|  Single-Page UI     | ------------------------------------> |  FastAPI Backend       |
|  app/static/        |                                       |  app/main.py           |
|  index.html         | <------------------------------------ |                        |
+---------------------+   answer + [p. X] citations + scores  +-----------+------------+
                                                                          |
                                     +------------------------------------+------------------------------------+
                                     |                                                                         |
                                     v                                                                         v
                       +---------------------------+                                            +-----------------------------+
                       |  RAG Pipeline             |                                            |  PostgreSQL 16 + pgvector   |
                       |  app/rag.py               |                                            |  app/db.py                  |
                       |                           |                                            |                             |
                       |  1. pypdf page extraction | ---- RETRIEVAL_DOCUMENT embeddings ------> |  documents                  |
                       |  2. ~500-char chunking    |                                            |  chunks (vector(768))       |
                       |     (~100-char overlap)   | <--- top-4 cosine distance (<=>) --------- |                             |
                       |  3. Grounded prompt       |                                            +-----------------------------+
                       |     + [p. X] citations    |
                       +-------------+-------------+
                                     |
                                     v
                       +---------------------------+
                       |  Google Gemini API        |
                       |  (google-genai SDK)       |
                       |  - gemini-embedding-001   |
                       |  - gemini-3.5-flash-lite  |
                       +---------------------------+
```

---

## Quick Start (Docker Compose)

### 1. Configure your environment

```bash
cp .env.example .env
```

Edit `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

> Get a key from Google AI Studio. Without a key, the app and database still start and pass `/health`, and the UI clearly displays `GEMINI_API_KEY missing`.

### 2. Build and run

```bash
docker compose up --build -d
```

### 3. Verify health

```bash
curl http://localhost:8000/health
```

Open **http://localhost:8000** in your browser to upload PDFs and ask grounded questions.

### 4. Stop services

```bash
docker compose down
```

(Add `-v` to also wipe the PostgreSQL volume.)

---

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serves the single-page web UI (`app/static/index.html`). |
| `GET` | `/health` | Returns DB status, pgvector extension version, Gemini key status, and document/chunk counts. |
| `GET` | `/documents` | Lists indexed documents (filename, page count, chunk count, timestamp). |
| `POST` | `/upload` | Accepts a multipart PDF file, extracts text per page, chunks, embeds, and indexes into pgvector. |
| `POST` | `/ask` | Accepts `{ "question": "...", "document_id": null }`, retrieves top-4 chunks via `<=>`, and returns a grounded answer with inline `[p. X]` citations. |
| `GET` | `/favicon.ico` | Serves an inline SVG favicon to avoid browser 404 console errors. |

When the retrieved context does not support an answer, the model returns the exact fallback:

```text
I could not find this information in the uploaded document.
```

---

## Running Evaluations (`evals/evals.py`)

`evals/evals.py` is a standalone script that evaluates retrieval **Hit Rate@4** against expected page numbers and keywords, and optionally checks grounded answer generation and fallback behavior.

1. Upload a PDF through the UI (or `POST /upload`).
2. Update `evals/sample_eval.json` with questions, expected page numbers, and expected keywords matching your PDF (or run it directly to test the schema).
3. Run the evaluator inside the running app container:

```bash
docker compose exec app python evals/evals.py evals/sample_eval.json
```

To also verify generated answers and the unanswerable fallback case (`Q5`):

```bash
docker compose exec app python evals/evals.py evals/sample_eval.json --check-answers
```

---

## Project Structure

```text
doclens-rag/
├── app/
│   ├── __init__.py
│   ├── config.py          # Env-driven Settings dataclass (models, DB URL, chunking)
│   ├── db.py              # psycopg v3 helpers, pgvector setup, `<=>` similarity SQL
│   ├── main.py            # FastAPI routes and startup lifespan hook
│   ├── rag.py             # pypdf extraction, chunking, embeddings, grounded QA
│   └── static/
│       └── index.html     # Single-file HTML + Tailwind + JS UI
├── evals/
│   ├── evals.py           # Standalone Hit Rate@4 evaluation CLI
│   └── sample_eval.json   # 5 sample QA pairs (4 grounded + 1 fallback)
├── Dockerfile
├── docker-compose.yml     # pgvector/pgvector:pg16 (with healthcheck) + FastAPI app
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Deployment Notes (Render / Railway)

Both **Render** and **Railway** deploy this app directly from the `Dockerfile`:

1. Provision a managed **PostgreSQL 16** database with the **pgvector** extension enabled (on Render PostgreSQL and Railway Postgres templates, `CREATE EXTENSION vector;` is supported out of the box and runs automatically on app startup in `init_db()`).
2. Set the following environment variables on the web service:
   - `DATABASE_URL` — your managed Postgres connection string
   - `GEMINI_API_KEY` — your Gemini API key
   - `EMBEDDING_MODEL` — defaults to `gemini-embedding-001`
   - `GENERATION_MODEL` — defaults to `gemini-3.5-flash-lite`
3. Deploy from GitHub using the included `Dockerfile`. Configure the platform health check path to `/health`.
4. Note: Uvicorn binds to port `8000` by default; on platforms that inject a dynamic `$PORT` (like Render), override the start command to:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
   ```

---

## Key Design Trade-Offs

- **Plain SQL (`psycopg` v3) over an ORM:** Keeping raw parameterized SQL makes the pgvector `<=>` cosine-distance query immediately readable and easy to inspect or tune.
- **Per-page overlapping chunking (~500 chars / ~100 overlap):** Chunking per page guarantees every chunk maps to one unambiguous `[p. X]` citation. The trade-off is that paragraphs spanning a page break are split across two chunks.
- **768-dim Matryoshka embeddings (`gemini-embedding-001`):** Truncating from 3072 to 768 dimensions and L2-normalizing reduces storage 4x and stays below pgvector's 2000-dimension limit for `HNSW` / `IVFFlat` indexes with minimal recall loss.
- **Exact scan vs. ANN index:** This minimal starter performs an exact cosine scan (100% recall, zero index build overhead for small-to-medium corpora). For 100k+ chunks, add an `HNSW` index (`CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);`).
- **Short-lived DB connections:** Opening a connection per query keeps `db.py` simple and stateless. Under concurrent production traffic, swap `get_connection()` for `psycopg_pool.ConnectionPool`.
- **Single-file frontend (Tailwind CDN + vanilla JS):** Zero build step or Node toolchain keeps the Docker image small and interview walkthrough focused on the RAG pipeline. For a production SPA, bundle assets and self-host CSS.
- **PDF text extraction only (`pypdf`):** Works fast on digital PDFs; scanned image-only PDFs return a clean `400` error rather than silently indexing empty text.
