"""BM25 sparse retriever using rank_bm25."""

import logging
from rank_bm25 import BM25Okapi

from src.models.schemas import Chunk, RetrievedChunk
from src.retrieval.base import Retriever

logger = logging.getLogger(__name__)


class BM25Retriever(Retriever):
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        # Tokenize all chunk texts for BM25
        tokenized = [chunk.text.lower().split() for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized)
        logger.info(f"BM25 index built over {len(chunks)} chunks")

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve using BM25 keyword matching."""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = scores.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append(
                    RetrievedChunk(
                        chunk=self.chunks[idx],
                        score=float(scores[idx]),
                    )
                )
        return results
