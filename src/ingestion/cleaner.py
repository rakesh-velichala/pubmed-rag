"""Text cleaning and normalization for PubMed abstracts."""

import re
import unicodedata


def clean_text(text: str) -> str:
    """Normalize and clean a text string from PubMed abstracts.

    Handles common issues: unicode artifacts, excessive whitespace,
    HTML remnants, and encoding problems in medical text.
    """
    if not text:
        return ""

    # Normalize unicode (e.g., accented characters, Greek letters)
    text = unicodedata.normalize("NFKC", text)

    # Remove HTML tags if any slipped through
    text = re.sub(r"<[^>]+>", "", text)

    # Fix common encoding artifacts
    text = text.replace("\xa0", " ")  # non-breaking space
    text = text.replace("\u2028", " ")  # line separator
    text = text.replace("\u2029", " ")  # paragraph separator

    # Normalize dashes and quotes
    text = re.sub(r"[\u2013\u2014]", "-", text)  # em/en dash → hyphen
    text = re.sub(r"[\u201c\u201d]", '"', text)  # smart quotes → plain
    text = re.sub(r"[\u2018\u2019]", "'", text)  # smart apostrophes → plain

    # Collapse multiple whitespace into single space
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_document_contexts(contexts: list[str]) -> list[str]:
    """Clean all context sections of a document."""
    return [clean_text(ctx) for ctx in contexts if clean_text(ctx)]
