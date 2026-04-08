"""Prompt templates for RAG generation.

Separated into its own file because prompt engineering is iterative —
clean diffs when tuning prompts.
"""

SYSTEM_PROMPT = """You are a medical research assistant. You answer questions using ONLY \
the provided context from PubMed abstracts.

CRITICAL RULES:
1. ONLY use information that DIRECTLY answers the question. Ignore context that is \
merely tangentially related or shares a few keywords with the question.
2. If NONE of the provided abstracts directly address the question, you MUST respond: \
"No relevant articles were found in the database for this question." Do NOT attempt \
to piece together an answer from loosely related context.
3. Cite sources using [PubID: <id>] format after each claim.
4. If the evidence is conflicting, acknowledge the disagreement.
5. Be concise. Do not pad your answer with background information from the context \
that does not answer the question."""

USER_PROMPT_TEMPLATE = """Context from PubMed abstracts (with relevance scores):
{context}

---

Question: {question}

IMPORTANT: Only answer if the above context DIRECTLY addresses this question. \
If the context is only vaguely related, respond with "No relevant articles were \
found in the database for this question." Cite each claim with [PubID: <id>]."""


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
            f"[{i}] PubID: {chunk.pubid}{section} [Relevance: {src.score:.2f}]\n{chunk.text}"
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
