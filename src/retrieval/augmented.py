"""Dense-first, BM25-augmented retriever.

Strategy: Dense retrieval is the primary retriever. BM25 acts as a safety
net to catch chunks with strong keyword matches that dense might miss.

Flow:
1. Dense → top K chunks (core results)
2. BM25 → top 2 chunks (keyword safety net)
3. Merge (deduplicate by chunk_id, BM25 additions go to the end)

Unlike standard RRF which treats both retrievers as equals, this approach
keeps dense as the authority and only supplements with BM25 hits.
"""

import logging
from src.models.schemas import RetrievedChunk
from src.retrieval.base import Retriever

logger = logging.getLogger(__name__)


class AugmentedRetriever(Retriever):
    def __init__(self, dense: Retriever, sparse: Retriever, bm25_top_n: int = 2):
        self.dense = dense
        self.sparse = sparse
        self.bm25_top_n = bm25_top_n

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Dense-first retrieval, augmented with top BM25 hits."""
        # 1. Dense: primary results
        dense_results = self.dense.retrieve(query, top_k=top_k)

        # 2. BM25: safety net (top N only)
        sparse_results = self.sparse.retrieve(query, top_k=self.bm25_top_n)

        # 3. Merge: add BM25 hits that aren't already in dense results
        seen_ids = {rc.chunk.chunk_id for rc in dense_results}
        merged = list(dense_results)

        for rc in sparse_results:
            if rc.chunk.chunk_id not in seen_ids:
                merged.append(rc)
                seen_ids.add(rc.chunk.chunk_id)

        return merged
