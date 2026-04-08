"""Ingestion script: load PubMedQA → clean → chunk → embed → index.

Supports progressive saving — embeds in batches and saves to FAISS
every N chunks, so you can stop anytime without losing progress.

Usage:
    python -m scripts.ingest                        # full corpus (labeled + unlabeled, max 30K)
    python -m scripts.ingest --labeled-only         # quick test with ~1K docs
    python -m scripts.ingest --max-docs 10000       # limit number of docs
    python -m scripts.ingest --resume               # resume from last checkpoint
    python -m scripts.ingest --skip-embed           # only chunk, skip embedding
"""

import argparse
import logging
import sys
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings
from src.ingestion.loader import load_pubmedqa, load_corpus
from src.ingestion.chunker import chunk_documents
from src.embedding.embedder import Embedder
from src.vectorstore.faiss_store import FAISSStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Save to FAISS every this many chunks
CHECKPOINT_EVERY = 5000


def save_chunks(chunks, output_path: str) -> None:
    """Save chunks as JSON lines."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")
    logger.info(f"Saved {len(chunks)} chunks to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Ingest PubMedQA data")
    parser.add_argument(
        "--labeled-only",
        action="store_true",
        help="Only load pqa_labeled (~1K docs) for quick testing",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=30000,
        help="Max number of docs to process (default: 30000)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing FAISS index, only embed new chunks",
    )
    parser.add_argument(
        "--skip-embed",
        action="store_true",
        help="Only chunk, skip embedding and indexing",
    )
    args = parser.parse_args()

    settings = get_settings()

    # Load documents
    if args.labeled_only:
        logger.info("Loading labeled subset only (quick mode)")
        documents = load_pubmedqa("pqa_labeled")
    else:
        documents = load_corpus()

    # Apply max-docs limit
    if args.max_docs and len(documents) > args.max_docs:
        logger.info(f"Limiting to {args.max_docs} docs (from {len(documents)})")
        documents = documents[:args.max_docs]

    # Chunk (document-level: one doc = one chunk for 91% of docs)
    chunks = chunk_documents(documents)

    # Report stats
    token_counts = [c.token_count for c in chunks]
    logger.info(f"Chunk stats: min={min(token_counts)}, max={max(token_counts)}, "
                f"avg={sum(token_counts)/len(token_counts):.0f}")

    # Save chunks
    save_chunks(chunks, settings.processed_chunks_path)

    if args.skip_embed:
        logger.info("Skipping embedding (--skip-embed). Done.")
        return

    # Load embedder
    embedder = Embedder(
        model_name=settings.embedding_model,
        query_prefix=settings.embedding_query_prefix,
    )

    # Resume from existing index if requested
    start_idx = 0
    if args.resume and Path(settings.faiss_index_path).exists():
        existing_store = FAISSStore.load(settings.faiss_index_path, settings.metadata_path)
        start_idx = len(existing_store)
        logger.info(f"Resuming from checkpoint: {start_idx} chunks already indexed")
        if start_idx >= len(chunks):
            logger.info("All chunks already indexed. Nothing to do.")
            return
        store = existing_store
    else:
        store = FAISSStore(dimension=embedder.dimension)

    # Embed and index progressively
    remaining_chunks = chunks[start_idx:]
    total = len(remaining_chunks)
    logger.info(f"Embedding {total} chunks (saving every {CHECKPOINT_EVERY})...")

    for batch_start in range(0, total, CHECKPOINT_EVERY):
        batch_end = min(batch_start + CHECKPOINT_EVERY, total)
        batch_chunks = remaining_chunks[batch_start:batch_end]

        logger.info(f"Embedding batch {batch_start}-{batch_end} of {total}...")
        texts = [c.text for c in batch_chunks]
        embeddings = embedder.embed_documents(texts, batch_size=64)

        store.add(embeddings, batch_chunks)

        # Save checkpoint
        store.save(settings.faiss_index_path, settings.metadata_path)
        logger.info(
            f"Checkpoint saved: {len(store)} total chunks indexed "
            f"({batch_end}/{total} in this run)"
        )

    logger.info(f"Ingestion complete. Total indexed: {len(store)} chunks.")


if __name__ == "__main__":
    main()
