"""FAISS vector store implementation.

Uses IndexFlatIP (inner product) since embeddings are L2-normalized,
making IP equivalent to cosine similarity. Brute-force is fast enough
for ~150K vectors on M1 (sub-millisecond).
"""

import logging
from pathlib import Path
import faiss
import numpy as np

from src.models.schemas import Chunk, RetrievedChunk
from src.vectorstore.base import VectorStore
from src.vectorstore.metadata import save_metadata, load_metadata

logger = logging.getLogger(__name__)


class FAISSStore(VectorStore):
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[Chunk] = []

    def add(self, embeddings: np.ndarray, chunks: list[Chunk]) -> None:
        """Add embeddings and chunks. Embeddings must be (N, dim) float32."""
        assert embeddings.shape[0] == len(chunks), (
            f"Mismatch: {embeddings.shape[0]} embeddings vs {len(chunks)} chunks"
        )
        assert embeddings.shape[1] == self.dimension, (
            f"Dimension mismatch: expected {self.dimension}, got {embeddings.shape[1]}"
        )
        self.index.add(embeddings)
        self.chunks.extend(chunks)
        logger.info(f"Added {len(chunks)} vectors. Total: {len(self)}")

    def search(
        self, query_embedding: np.ndarray, top_k: int = 5
    ) -> list[RetrievedChunk]:
        """Search for top_k nearest neighbors by cosine similarity."""
        if len(self) == 0:
            return []

        top_k = min(top_k, len(self))
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for missing results
                continue
            results.append(
                RetrievedChunk(chunk=self.chunks[idx], score=float(score))
            )
        return results

    def save(self, index_path: str, metadata_path: str) -> None:
        """Save FAISS index and metadata sidecar to disk."""
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, index_path)
        save_metadata(self.chunks, metadata_path)
        logger.info(f"Saved index ({len(self)} vectors) to {index_path}")

    @classmethod
    def load(cls, index_path: str, metadata_path: str) -> "FAISSStore":
        """Load a saved FAISS index and metadata from disk."""
        index = faiss.read_index(index_path)
        chunks = load_metadata(metadata_path)
        assert index.ntotal == len(chunks), (
            f"Index/metadata mismatch: {index.ntotal} vs {len(chunks)}"
        )

        store = cls(dimension=index.d)
        store.index = index
        store.chunks = chunks
        logger.info(f"Loaded index with {len(chunks)} vectors from {index_path}")
        return store

    def __len__(self) -> int:
        return self.index.ntotal
