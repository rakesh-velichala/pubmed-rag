"""Run RAGAS evaluation on the RAG pipeline.

Usage:
    python -m scripts.evaluate
    python -m scripts.evaluate --sample-size 20
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings
from src.pipeline.rag import build_pipeline
from src.evaluation.evaluator import run_evaluation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Number of samples to evaluate (default: from settings)",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.sample_size:
        settings.eval_sample_size = args.sample_size

    logger.info("Building pipeline...")
    pipeline = build_pipeline(settings)

    logger.info("Starting evaluation...")
    results = run_evaluation(pipeline, settings)

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    for metric, score in results["metrics"].items():
        print(f"  {metric:40s}: {score:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
