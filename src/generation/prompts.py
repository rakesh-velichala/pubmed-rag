"""Prompt templates for RAG generation.

Separated into its own file because prompt engineering is iterative —
clean diffs when tuning prompts.
"""

SYSTEM_PROMPT = """You are a medical research assistant. You answer questions using ONLY \
the provided context from PubMed abstracts.

CRITICAL RULES:
1. Answer using the provided context. The context may use medical terminology, \
abbreviations, or specific subtypes (e.g., "neural tube defects" for "birth defects") \
— treat these as relevant if they address the same topic.
2. If NONE of the provided abstracts are related to the topic of the question, respond: \
"No relevant articles were found in the database for this question." Only say this \
when the context is about completely unrelated topics.
3. Cite sources using [PubID: <id>] format after each claim.
4. If the evidence is conflicting, acknowledge the disagreement.
5. Be concise. Do not pad your answer with background information from the context \
that does not answer the question."""

USER_PROMPT_TEMPLATE = """Context from PubMed abstracts (with relevance scores):
{context}

---

Question: {question}

Answer based on the above context. The context may use medical terminology or \
specific subtypes related to the question — use them if relevant. Only say \
"No relevant articles were found in the database for this question" if the \
context is about completely unrelated topics. Cite each claim with [PubID: <id>]."""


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
