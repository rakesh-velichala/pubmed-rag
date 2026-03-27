"""Sentence-aware chunking for medical abstracts.

Splits text on sentence boundaries while respecting token limits.
Uses nltk for sentence detection and tiktoken for token counting.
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


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens using tiktoken (matches OpenAI tokenization)."""
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def sentence_tokenize(text: str) -> list[str]:
    """Split text into sentences using nltk punkt."""
    return nltk.sent_tokenize(text)


def chunk_text(
    text: str,
    chunk_size: int = 400,
    chunk_overlap: int = 75,
) -> list[str]:
    """Split text into chunks at sentence boundaries within token limits.

    Strategy:
    1. Split into sentences
    2. Greedily pack sentences into chunks up to chunk_size tokens
    3. For overlap, include trailing sentences from previous chunk
       that fit within chunk_overlap tokens
    """
    sentences = sentence_tokenize(text)
    if not sentences:
        return []

    # Pre-compute token counts for each sentence
    sentence_tokens = [count_tokens(s) for s in sentences]

    chunks = []
    current_start = 0

    while current_start < len(sentences):
        # Greedily pack sentences into this chunk
        current_tokens = 0
        current_end = current_start

        while current_end < len(sentences):
            added = sentence_tokens[current_end]
            if current_tokens + added > chunk_size and current_end > current_start:
                break
            current_tokens += added
            current_end += 1

        # Build chunk text
        chunk_sentences = sentences[current_start:current_end]
        chunks.append(" ".join(chunk_sentences))

        # Find next start: move forward, but allow overlap
        # Walk backward from current_end to find overlap boundary
        if current_end >= len(sentences):
            break

        overlap_tokens = 0
        overlap_start = current_end
        for i in range(current_end - 1, current_start - 1, -1):
            if overlap_tokens + sentence_tokens[i] > chunk_overlap:
                break
            overlap_tokens += sentence_tokens[i]
            overlap_start = i

        # Ensure we make forward progress
        current_start = max(overlap_start, current_start + 1)

    return chunks


def chunk_document(
    doc: Document,
    chunk_size: int = 400,
    chunk_overlap: int = 75,
) -> list[Chunk]:
    """Chunk a single Document into Chunk objects with metadata.

    Processes each section separately to preserve section boundaries,
    then combines into a flat list of chunks.
    """
    cleaned_contexts = clean_document_contexts(doc.contexts)
    all_chunks = []
    chunk_idx = 0

    for i, context_text in enumerate(cleaned_contexts):
        section_label = doc.labels[i] if i < len(doc.labels) else None
        text_chunks = chunk_text(context_text, chunk_size, chunk_overlap)

        for text in text_chunks:
            chunk = Chunk(
                chunk_id=f"{doc.pubid}_{chunk_idx}",
                pubid=doc.pubid,
                text=text,
                section=section_label,
                token_count=count_tokens(text),
            )
            all_chunks.append(chunk)
            chunk_idx += 1

    # If sections are empty but there's a long_answer, chunk that instead
    if not all_chunks and doc.long_answer:
        cleaned = clean_text(doc.long_answer)
        text_chunks = chunk_text(cleaned, chunk_size, chunk_overlap)
        for text in text_chunks:
            chunk = Chunk(
                chunk_id=f"{doc.pubid}_{chunk_idx}",
                pubid=doc.pubid,
                text=text,
                section="LONG_ANSWER",
                token_count=count_tokens(text),
            )
            all_chunks.append(chunk)
            chunk_idx += 1

    return all_chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 400,
    chunk_overlap: int = 75,
) -> list[Chunk]:
    """Chunk all documents. Returns flat list of all chunks."""
    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc, chunk_size, chunk_overlap))

    logger.info(
        f"Chunked {len(documents)} documents into {len(all_chunks)} chunks"
    )
    return all_chunks
