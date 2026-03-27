"""Dense (vector) retriever using embeddings + vector store."""

from src.embedding.embedder import Embedder
from src.models.schemas import RetrievedChunk
from src.retrieval.base import Retriever
from src.vectorstore.base import VectorStore


class DenseRetriever(Retriever):
    def __init__(self, embedder: Embedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Embed query and search vector store."""
        query_embedding = self.embedder.embed_query(query)
        return self.vector_store.search(query_embedding, top_k=top_k)
