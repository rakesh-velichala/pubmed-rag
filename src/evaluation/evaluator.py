"""RAGAS evaluation harness for the RAG pipeline.

Uses pqa_labeled ground truth to compute:
- Faithfulness: does the answer stay grounded in retrieved context?
- Answer relevancy: is the answer relevant to the question?
- Context precision: are the retrieved chunks relevant?
- Context recall: did retrieval find the needed information?

Important: RAGAS metrics require a strong LLM judge. Use OpenAI
for evaluation even if the pipeline uses Ollama.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

from config.settings import Settings
from src.models.schemas import QueryResult
from src.pipeline.rag import RAGPipeline

logger = logging.getLogger(__name__)


def run_evaluation(
    pipeline: RAGPipeline,
    settings: Settings,
    output_dir: str | None = None,
) -> dict:
    """Run RAGAS evaluation on the pqa_labeled subset.

    Returns dict with metric scores.
    """
    from datasets import load_dataset
    from ragas import evaluate
    from ragas.metrics import (
        Faithfulness,
        ResponseRelevancy,
        LLMContextPrecisionWithoutReference,
        LLMContextRecall,
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas import EvaluationDataset, SingleTurnSample

    # Load ground truth
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    sample_size = min(settings.eval_sample_size, len(ds))
    ds = ds.select(range(sample_size))
    logger.info(f"Evaluating on {sample_size} samples from pqa_labeled")

    # Run pipeline on each question and collect results
    samples = []
    for i, row in enumerate(ds):
        question = row["question"]
        logger.info(f"[{i+1}/{sample_size}] {question[:80]}...")

        result = pipeline.query(question, top_k=settings.top_k)

        # Build ground truth reference from long_answer
        reference = row.get("long_answer", "")

        sample = SingleTurnSample(
            user_input=question,
            response=result.answer,
            retrieved_contexts=[s.chunk.text for s in result.sources],
            reference=reference,
        )
        samples.append(sample)

    eval_dataset = EvaluationDataset(samples=samples)

    # Set up RAGAS LLM judge
    if settings.eval_llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        judge_llm = LangchainLLMWrapper(ChatOpenAI(
            model="gpt-4o-mini",
            api_key=settings.openai_api_key,
        ))
    else:
        raise ValueError(
            "RAGAS evaluation requires a strong LLM judge. "
            "Set EVAL_LLM_PROVIDER=openai in .env"
        )

    # Run RAGAS
    metrics = [
        Faithfulness(llm=judge_llm),
        ResponseRelevancy(llm=judge_llm),
        LLMContextPrecisionWithoutReference(llm=judge_llm),
        LLMContextRecall(llm=judge_llm),
    ]

    logger.info("Running RAGAS evaluation...")
    results = evaluate(dataset=eval_dataset, metrics=metrics)

    # Save results
    if output_dir is None:
        output_dir = settings.log_dir

    output_path = Path(output_dir) / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    eval_output = {
        "timestamp": datetime.now().isoformat(),
        "sample_size": sample_size,
        "llm_provider": pipeline.llm.name,
        "use_hybrid_search": settings.use_hybrid_search,
        "use_reranker": settings.use_reranker,
        "metrics": {k: float(v) for k, v in results.items()},
    }

    with open(output_path, "w") as f:
        json.dump(eval_output, f, indent=2)

    logger.info(f"Evaluation results saved to {output_path}")
    logger.info(f"Metrics: {eval_output['metrics']}")
    return eval_output
