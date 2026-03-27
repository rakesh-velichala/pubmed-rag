"""Metadata sidecar: serialize/deserialize Chunk objects to JSONL.

FAISS only stores vectors + integer IDs. Rich metadata (pubid, section,
full text) is stored in a parallel JSONL file where line i corresponds
to FAISS index position i.
"""

import json
from pathlib import Path
from src.models.schemas import Chunk


def save_metadata(chunks: list[Chunk], path: str) -> None:
    """Save chunks as JSONL, one per line."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")


def load_metadata(path: str) -> list[Chunk]:
    """Load chunks from JSONL."""
    chunks = []
    with open(path) as f:
        for line in f:
            chunks.append(Chunk.model_validate_json(line.strip()))
    return chunks
