"""Shared Pydantic models used across all modules."""

from datetime import datetime
from pydantic import BaseModel, Field


class Document(BaseModel):
    """A raw document from PubMedQA before chunking."""

    pubid: str
    question: str
    contexts: list[str]  # abstract sections
    labels: list[str]  # section labels (BACKGROUND, METHODS, etc.)
    meshes: list[str] = Field(default_factory=list)
    long_answer: str = ""
    final_decision: str | None = None  # yes/no/maybe (None for unlabeled)


class Chunk(BaseModel):
    """A chunk of text ready for embedding."""

    chunk_id: str  # f"{pubid}_{chunk_idx}"
    pubid: str
    text: str
    section: str | None = None  # which section(s) this chunk spans
    token_count: int = 0


class RetrievedChunk(BaseModel):
    """A chunk returned from retrieval with a similarity score."""

    chunk: Chunk
    score: float


class QueryResult(BaseModel):
    """Complete result from the RAG pipeline."""

    query: str
    answer: str
    sources: list[RetrievedChunk]
    llm_provider: str
    latency_ms: float
    timestamp: datetime = Field(default_factory=datetime.now)
