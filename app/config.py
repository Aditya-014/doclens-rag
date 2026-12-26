"""Application configuration loaded strictly from environment variables.

Keeping all tunable settings in one module makes it easy to inspect defaults,
swap Gemini models, or adjust chunking parameters without touching business logic.
"""

from dataclasses import dataclass
import os

from dotenv import load_dotenv

# Load variables from a local .env file when running outside Docker.
# In Docker Compose, environment variables are injected directly into the container.
load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for DocLens RAG."""

    gemini_api_key: str
    database_url: str
    embedding_model: str
    generation_model: str
    embedding_dim: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_upload_mb: int

    @property
    def gemini_configured(self) -> bool:
        """Return True when a non-placeholder Gemini API key is present."""
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"


def load_settings() -> Settings:
    """Read configuration from environment variables with sensible defaults."""
    chunk_size = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "100"))
    if chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be strictly smaller than CHUNK_SIZE.")

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql://doclens:doclens@localhost:5432/doclens",
        ).strip(),
        # gemini-embedding-001 supports task_type and Matryoshka output_dimensionality.
        # 768 dims balances recall against storage and stays under pgvector's 2000-dim index limit.
        embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip(),
        # gemini-3.5-flash-lite is the fast, low-cost GA model for document QA.
        generation_model=os.getenv("GENERATION_MODEL", "gemini-3.5-flash-lite").strip(),
        embedding_dim=int(os.getenv("EMBEDDING_DIM", "768")),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=int(os.getenv("TOP_K", "4")),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "20")),
    )


settings = load_settings()
