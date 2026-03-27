"""Ingestion script: load PubMedQA → clean → chunk → embed → index.

Usage:
    python -m scripts.ingest                  # full corpus (labeled + unlabeled)
    python -m scripts.ingest --labeled-only   # quick test with ~1K docs
    python -m scripts.ingest --skip-embed     # only chunk, skip embedding
"""

import argparse
import logging
import sys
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

    # Chunk
    chunks = chunk_documents(
        documents,
        chunk_size=settings.chunk_size_tokens,
        chunk_overlap=settings.chunk_overlap_tokens,
    )

    # Report stats
    token_counts = [c.token_count for c in chunks]
    logger.info(f"Chunk stats: min={min(token_counts)}, max={max(token_counts)}, "
                f"avg={sum(token_counts)/len(token_counts):.0f}")

    # Save chunks
    save_chunks(chunks, settings.processed_chunks_path)

    if args.skip_embed:
        logger.info("Skipping embedding (--skip-embed). Done.")
        return

    # Embed
    embedder = Embedder(
        model_name=settings.embedding_model,
        query_prefix=settings.embedding_query_prefix,
    )
    texts = [c.text for c in chunks]
    embeddings = embedder.embed_documents(texts, batch_size=64)

    # Index
    store = FAISSStore(dimension=embedder.dimension)
    store.add(embeddings, chunks)
    store.save(settings.faiss_index_path, settings.metadata_path)

    logger.info("Ingestion + indexing complete.")


if __name__ == "__main__":
    main()
