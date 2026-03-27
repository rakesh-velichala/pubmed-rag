"""Abstract retriever interface."""

from abc import ABC, abstractmethod
from src.models.schemas import RetrievedChunk


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve the top_k most relevant chunks for a query."""
        ...
