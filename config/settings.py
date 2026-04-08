"""Central configuration via pydantic-settings. All modules read from here."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root = parent of config/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM ---
    llm_provider: str = "ollama"  # "ollama" or "openai"
    ollama_model: str = "llama3.2:3b"
    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # --- Embedding ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_query_prefix: str = (
        "Represent this sentence for searching relevant passages: "
    )
    embedding_dimension: int = 384

    # --- Chunking ---
    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 75

    # --- Retrieval ---
    top_k: int = 5
    relevance_threshold: float = 0.75  # chunks below this score are filtered out
    retrieval_mode: str = "dense"  # "dense", "hybrid", or "augmented"
    use_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    hybrid_initial_k: int = 20  # fetch more candidates before reranking
    bm25_top_n: int = 2  # number of BM25 results to add in augmented mode

    # --- Data paths ---
    data_dir: str = str(PROJECT_ROOT / "data")
    faiss_index_path: str = str(PROJECT_ROOT / "data" / "index" / "faiss.index")
    metadata_path: str = str(PROJECT_ROOT / "data" / "index" / "metadata.jsonl")
    processed_chunks_path: str = str(
        PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    )
    log_dir: str = str(PROJECT_ROOT / "data" / "logs")

    # --- Evaluation ---
    eval_llm_provider: str = "openai"
    eval_sample_size: int = 50

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000


def get_settings() -> Settings:
    """Return a Settings instance. Call once at startup, pass around."""
    return Settings()
