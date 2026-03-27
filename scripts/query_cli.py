"""Interactive CLI for testing the RAG pipeline.

Usage:
    python -m scripts.query_cli
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings
from src.pipeline.rag import build_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    settings = get_settings()
    logger.info("Building RAG pipeline...")
    pipeline = build_pipeline(settings)
    logger.info("Pipeline ready. Type your questions (Ctrl+C to exit).\n")

    while True:
        try:
            question = input("\nQuestion: ").strip()
            if not question:
                continue

            result = pipeline.query(question, top_k=settings.top_k)

            print(f"\n{'='*60}")
            print(f"Answer ({result.llm_provider}, {result.latency_ms:.0f}ms):")
            print(f"{'='*60}")
            print(result.answer)

            print(f"\n{'─'*60}")
            print(f"Sources ({len(result.sources)} chunks):")
            print(f"{'─'*60}")
            for i, src in enumerate(result.sources, 1):
                section = f" [{src.chunk.section}]" if src.chunk.section else ""
                print(f"\n  [{i}] PubID: {src.chunk.pubid}{section} "
                      f"(score: {src.score:.4f})")
                # Show first 150 chars of the chunk
                preview = src.chunk.text[:150]
                if len(src.chunk.text) > 150:
                    preview += "..."
                print(f"      {preview}")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
