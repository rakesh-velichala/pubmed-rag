"""Load PubMedQA dataset from HuggingFace and convert to Document objects."""

import logging
from datasets import load_dataset
from src.models.schemas import Document

logger = logging.getLogger(__name__)


def load_pubmedqa(subset: str = "pqa_labeled") -> list[Document]:
    """Load a PubMedQA subset and return as Document objects.

    Args:
        subset: One of "pqa_labeled", "pqa_unlabeled", "pqa_artificial".
                - pqa_labeled (~1K): expert-annotated, has final_decision + long_answer
                - pqa_unlabeled (~61K): no annotations, good for expanding corpus
                - pqa_artificial (~211K): machine-generated, large but noisy
    """
    logger.info(f"Loading PubMedQA subset: {subset}")
    ds = load_dataset("qiaojin/PubMedQA", subset, split="train")
    logger.info(f"Loaded {len(ds)} records from {subset}")

    documents = []
    for row in ds:
        # PubMedQA context field contains: contexts (list[str]) and labels (list[str])
        context = row.get("context", {})
        contexts = context.get("contexts", []) if isinstance(context, dict) else []
        labels = context.get("labels", []) if isinstance(context, dict) else []

        doc = Document(
            pubid=str(row["pubid"]),
            question=row.get("question", ""),
            contexts=contexts,
            labels=labels,
            meshes=row.get("meshes", []) or [],
            long_answer=row.get("long_answer", "") or "",
            final_decision=row.get("final_decision"),
        )
        documents.append(doc)

    logger.info(f"Converted {len(documents)} documents")
    return documents


def load_corpus(
    include_labeled: bool = True,
    include_unlabeled: bool = True,
) -> list[Document]:
    """Load the full corpus for indexing.

    By default loads pqa_labeled + pqa_unlabeled (~62K docs).
    Skips pqa_artificial to conserve memory on 8GB machines.
    """
    documents = []

    if include_labeled:
        documents.extend(load_pubmedqa("pqa_labeled"))

    if include_unlabeled:
        documents.extend(load_pubmedqa("pqa_unlabeled"))

    logger.info(f"Total corpus: {len(documents)} documents")
    return documents
