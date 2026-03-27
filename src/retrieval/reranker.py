"""Cross-encoder reranker for improving retrieval precision.

Takes query + candidate chunks, re-scores with a cross-encoder model,
and returns the top-k by new score. Applied after initial retrieval
(dense or hybrid) and before generation.
"""

import logging
from sentence_transformers import CrossEncoder

from src.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        logger.info(f"Loading reranker model: {model_name}")
        self.model = CrossEncoder(model_name)
        logger.info("Reranker ready")

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Re-score candidates with cross-encoder and return top-k."""
        if not candidates:
            return []

        # Build (query, passage) pairs for cross-encoder
        pairs = [(query, rc.chunk.text) for rc in candidates]
        scores = self.model.predict(pairs)

        # Attach new scores and sort
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for rc, score in scored[:top_k]:
            results.append(
                RetrievedChunk(chunk=rc.chunk, score=float(score))
            )

        return results
