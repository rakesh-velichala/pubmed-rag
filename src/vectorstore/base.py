"""Abstract vector store interface.

Any vector store implementation (FAISS, Chroma, Qdrant, Pinecone)
must implement this interface. The rest of the codebase never
imports a specific vector store directly.
"""

from abc import ABC, abstractmethod
import numpy as np
from src.models.schemas import Chunk, RetrievedChunk


class VectorStore(ABC):
    @abstractmethod
    def add(self, embeddings: np.ndarray, chunks: list[Chunk]) -> None:
        """Add embeddings and their corresponding chunks to the store."""
        ...

    @abstractmethod
    def search(
        self, query_embedding: np.ndarray, top_k: int = 5
    ) -> list[RetrievedChunk]:
        """Search for the top_k most similar chunks."""
        ...

    @abstractmethod
    def save(self, index_path: str, metadata_path: str) -> None:
        """Persist the index and metadata to disk."""
        ...

    @classmethod
    @abstractmethod
    def load(cls, index_path: str, metadata_path: str) -> "VectorStore":
        """Load a previously saved index from disk."""
        ...

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of stored vectors."""
        ...
