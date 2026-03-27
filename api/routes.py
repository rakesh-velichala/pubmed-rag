"""FastAPI route handlers."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from api.dependencies import get_pipeline
from config.settings import get_settings
from src.models.schemas import QueryResult
from src.pipeline.rag import RAGPipeline

router = APIRouter()


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    index_size: int
    hybrid_search: bool
    reranker: bool


@router.post("/query", response_model=QueryResult)
def query(request: QueryRequest, pipeline: RAGPipeline = Depends(get_pipeline)):
    """Run a RAG query and return the answer with sources."""
    return pipeline.query(request.question, top_k=request.top_k)


@router.get("/health", response_model=HealthResponse)
def health(pipeline: RAGPipeline = Depends(get_pipeline)):
    """Health check with pipeline info."""
    settings = get_settings()
    return HealthResponse(
        status="healthy",
        llm_provider=pipeline.llm.name,
        index_size=len(pipeline.retriever.vector_store)
        if hasattr(pipeline.retriever, "vector_store")
        else -1,
        hybrid_search=settings.use_hybrid_search,
        reranker=settings.use_reranker,
    )
