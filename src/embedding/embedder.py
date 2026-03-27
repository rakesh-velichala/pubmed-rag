"""Embedding generation using sentence-transformers (BGE-small-en-v1.5).

BGE models require a query prefix for asymmetric search:
- Documents are embedded WITHOUT prefix
- Queries are embedded WITH prefix
Getting this wrong significantly degrades retrieval quality.
"""

import logging
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, model_name: str, query_prefix: str = ""):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.query_prefix = query_prefix
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.dimension}")

    def embed_documents(
        self, texts: list[str], batch_size: int = 64
    ) -> np.ndarray:
        """Embed documents (no prefix). Returns (N, dim) float32 array."""
        logger.info(f"Embedding {len(texts)} documents (batch_size={batch_size})")
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query (with BGE prefix). Returns (1, dim) float32 array."""
        prefixed = self.query_prefix + query
        embedding = self.model.encode(
            [prefixed],
            normalize_embeddings=True,
        )
        return embedding.astype(np.float32)
