"""RAG pipeline orchestrator — ties retrieval + generation together.

Also provides build_pipeline() factory that reads config and
instantiates the correct retriever and LLM provider.
"""

import logging
import time
from datetime import datetime

from config.settings import Settings, get_settings
from src.embedding.embedder import Embedder
from src.generation.base import LLMProvider
from src.generation.ollama_provider import OllamaProvider
from src.generation.openai_provider import OpenAIProvider
from src.generation.prompts import build_prompt
from src.models.schemas import QueryResult, RetrievedChunk
from src.retrieval.base import Retriever
from src.retrieval.dense import DenseRetriever
from src.vectorstore.faiss_store import FAISSStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        reranker=None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.reranker = reranker

    def query(self, question: str, top_k: int = 5) -> QueryResult:
        """Run the full RAG pipeline: retrieve → (rerank) → generate."""
        start = time.time()

        # 1. Retrieve
        fetch_k = top_k * 4 if self.reranker else top_k
        candidates = self.retriever.retrieve(question, top_k=fetch_k)

        # 2. Rerank (if enabled)
        if self.reranker and candidates:
            candidates = self.reranker.rerank(question, candidates, top_k=top_k)
        else:
            candidates = candidates[:top_k]

        # 3. Generate
        system_prompt, user_prompt = build_prompt(question, candidates)
        answer = self.llm.generate(user_prompt, system_prompt=system_prompt)

        latency = (time.time() - start) * 1000

        return QueryResult(
            query=question,
            answer=answer,
            sources=candidates,
            llm_provider=self.llm.name,
            latency_ms=latency,
            timestamp=datetime.now(),
        )


def build_pipeline(settings: Settings | None = None) -> RAGPipeline:
    """Factory: build a RAGPipeline from settings.

    Reads config to decide:
    - Which LLM provider (ollama vs openai)
    - Which retriever (dense vs hybrid)
    - Whether to use a reranker
    """
    if settings is None:
        settings = get_settings()

    # Embedder (shared by retriever)
    embedder = Embedder(
        model_name=settings.embedding_model,
        query_prefix=settings.embedding_query_prefix,
    )

    # Vector store
    store = FAISSStore.load(settings.faiss_index_path, settings.metadata_path)

    # Retriever
    if settings.use_hybrid_search:
        from src.retrieval.hybrid import HybridRetriever
        from src.retrieval.sparse import BM25Retriever

        dense = DenseRetriever(embedder, store)
        sparse = BM25Retriever(store.chunks)
        retriever = HybridRetriever(dense, sparse)
        logger.info("Using hybrid retriever (dense + BM25)")
    else:
        retriever = DenseRetriever(embedder, store)
        logger.info("Using dense retriever")

    # Reranker
    reranker = None
    if settings.use_reranker:
        from src.retrieval.reranker import Reranker

        reranker = Reranker(model_name=settings.reranker_model)
        logger.info(f"Reranker enabled: {settings.reranker_model}")

    # LLM
    if settings.llm_provider == "openai":
        llm = OpenAIProvider(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
        )
    else:
        llm = OllamaProvider(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
        )

    return RAGPipeline(retriever=retriever, llm=llm, reranker=reranker)
