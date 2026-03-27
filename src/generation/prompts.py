"""Prompt templates for RAG generation.

Separated into its own file because prompt engineering is iterative —
clean diffs when tuning prompts.
"""

SYSTEM_PROMPT = """You are a medical research assistant. Your role is to answer questions \
using ONLY the provided context from PubMed abstracts.

Rules:
1. Base your answer ONLY on the provided context — do not use prior knowledge.
2. Cite sources using [PubID: <id>] format after each claim.
3. If the evidence is conflicting, acknowledge the disagreement.
4. If the context is insufficient to answer, state that clearly.
5. Be concise but thorough. Use medical terminology appropriately."""

USER_PROMPT_TEMPLATE = """Context from PubMed abstracts:
{context}

---

Question: {question}

Provide a well-structured answer based ONLY on the above context. \
Cite each claim with [PubID: <id>]."""


def format_context(sources: list) -> str:
    """Format retrieved chunks into a context string for the LLM.

    Args:
        sources: list of RetrievedChunk objects
    """
    parts = []
    for i, src in enumerate(sources, 1):
        chunk = src.chunk
        section = f" ({chunk.section})" if chunk.section else ""
        parts.append(
            f"[{i}] PubID: {chunk.pubid}{section}\n{chunk.text}"
        )
    return "\n\n".join(parts)


def build_prompt(question: str, sources: list) -> tuple[str, str]:
    """Build system and user prompts for the LLM.

    Returns:
        (system_prompt, user_prompt)
    """
    context = format_context(sources)
    user_prompt = USER_PROMPT_TEMPLATE.format(
        context=context,
        question=question,
    )
    return SYSTEM_PROMPT, user_prompt
