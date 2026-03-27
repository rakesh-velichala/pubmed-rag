"""Hybrid retriever: combines dense (vector) and sparse (BM25) retrieval.

Uses Reciprocal Rank Fusion (RRF) to merge ranked lists:
    RRF_score(d) = sum(1 / (k + rank_i(d))) for each retriever i

RRF is simple, effective, and doesn't require score normalization.
"""

import logging
from src.models.schemas import RetrievedChunk
from src.retrieval.base import Retriever

logger = logging.getLogger(__name__)

# Standard RRF constant — higher values reduce the impact of rank position
RRF_K = 60


class HybridRetriever(Retriever):
    def __init__(self, dense: Retriever, sparse: Retriever):
        self.dense = dense
        self.sparse = sparse

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve from both dense and sparse, fuse with RRF."""
        # Fetch more candidates from each retriever
        fetch_k = top_k * 4
        dense_results = self.dense.retrieve(query, top_k=fetch_k)
        sparse_results = self.sparse.retrieve(query, top_k=fetch_k)

        # Build RRF scores keyed by chunk_id
        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, RetrievedChunk] = {}

        for rank, rc in enumerate(dense_results):
            cid = rc.chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1.0 / (RRF_K + rank + 1)
            chunk_map[cid] = rc

        for rank, rc in enumerate(sparse_results):
            cid = rc.chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1.0 / (RRF_K + rank + 1)
            if cid not in chunk_map:
                chunk_map[cid] = rc

        # Sort by RRF score descending
        sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

        results = []
        for cid in sorted_ids[:top_k]:
            rc = chunk_map[cid]
            results.append(
                RetrievedChunk(chunk=rc.chunk, score=rrf_scores[cid])
            )

        return results
