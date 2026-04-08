"""Document-level chunking for medical abstracts.

Most PubMedQA abstracts are 100-400 tokens — small enough to be one chunk.
We concatenate question + all sections + long_answer into a single chunk.
Only the rare long abstracts (>512 tokens, ~8% of docs) get split.
"""

import logging
import tiktoken
import nltk

from src.models.schemas import Document, Chunk
from src.ingestion.cleaner import clean_text, clean_document_contexts

logger = logging.getLogger(__name__)

# Download punkt tokenizer on first use
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

# BGE-small max input is 512 tokens — chunks beyond this get truncated during embedding
MAX_CHUNK_TOKENS = 512


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens using tiktoken (matches OpenAI tokenization)."""
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def build_document_text(doc: Document) -> str:
    """Combine question + abstract sections + long_answer into one text block.

    Format:
        Question: <question> [BACKGROUND] <text> [RESULTS] <text> ... Summary: <long_answer>
    """
    cleaned_contexts = clean_document_contexts(doc.contexts)

    parts = []

    # Abstract sections with inline labels
    # Note: question (paper title) is stored as metadata, NOT in the chunk text.
    # Including it would cause near-exact matching during evaluation, inflating scores.
    for i, context_text in enumerate(cleaned_contexts):
        label = doc.labels[i] if i < len(doc.labels) else None
        if label:
            parts.append(f"[{label}] {context_text}")
        else:
            parts.append(context_text)

    # Append long_answer as summary
    if doc.long_answer:
        cleaned_answer = clean_text(doc.long_answer)
        if cleaned_answer:
            parts.append(f"Summary: {cleaned_answer}")

    return " ".join(parts)


def split_long_text(text: str, max_tokens: int = MAX_CHUNK_TOKENS) -> list[str]:
    """Split text that exceeds max_tokens at sentence boundaries.

    Only called for the ~8% of docs that exceed 512 tokens.
    Uses overlap of ~75 tokens to preserve context across splits.
    """
    sentences = nltk.sent_tokenize(text)
    if not sentences:
        return [text] if text.strip() else []

    sentence_tokens = [count_tokens(s) for s in sentences]
    overlap = 75

    chunks = []
    current_start = 0

    while current_start < len(sentences):
        current_tokens = 0
        current_end = current_start

        while current_end < len(sentences):
            if current_tokens + sentence_tokens[current_end] > max_tokens and current_end > current_start:
                break
            current_tokens += sentence_tokens[current_end]
            current_end += 1

        chunks.append(" ".join(sentences[current_start:current_end]))

        if current_end >= len(sentences):
            break

        # Find overlap start
        overlap_tokens = 0
        overlap_start = current_end
        for i in range(current_end - 1, current_start - 1, -1):
            if overlap_tokens + sentence_tokens[i] > overlap:
                break
            overlap_tokens += sentence_tokens[i]
            overlap_start = i

        current_start = max(overlap_start, current_start + 1)

    return chunks


def chunk_document(doc: Document) -> list[Chunk]:
    """Convert a Document into one or more Chunks.

    Strategy: one doc = one chunk (91% of cases).
    Only splits if the combined text exceeds 512 tokens.
    """
    full_text = build_document_text(doc)

    if not full_text.strip():
        return []

    token_count = count_tokens(full_text)

    if token_count <= MAX_CHUNK_TOKENS:
        # Most docs: single chunk
        return [Chunk(
            chunk_id=f"{doc.pubid}_0",
            pubid=doc.pubid,
            text=full_text,
            section=None,
            token_count=token_count,
        )]
    else:
        # Rare long docs: split at sentence boundaries
        text_pieces = split_long_text(full_text)
        return [
            Chunk(
                chunk_id=f"{doc.pubid}_{idx}",
                pubid=doc.pubid,
                text=piece,
                section=None,
                token_count=count_tokens(piece),
            )
            for idx, piece in enumerate(text_pieces)
        ]


def chunk_documents(documents: list[Document]) -> list[Chunk]:
    """Chunk all documents. Returns flat list of all chunks."""
    all_chunks = []
    split_count = 0
    for doc in documents:
        chunks = chunk_document(doc)
        if len(chunks) > 1:
            split_count += 1
        all_chunks.extend(chunks)

    logger.info(
        f"Chunked {len(documents)} documents into {len(all_chunks)} chunks "
        f"({split_count} docs were split)"
    )
    return all_chunks
