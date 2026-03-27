"""FastAPI dependency injection for the RAG pipeline."""

from src.pipeline.rag import RAGPipeline

# Singleton pipeline instance, initialized at app startup
_pipeline: RAGPipeline | None = None


def set_pipeline(pipeline: RAGPipeline) -> None:
    global _pipeline
    _pipeline = pipeline


def get_pipeline() -> RAGPipeline:
    if _pipeline is None:
        raise RuntimeError("Pipeline not initialized. Check app startup.")
    return _pipeline
