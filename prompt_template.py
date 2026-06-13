"""
prompt_template.py
──────────────────
Defines the strict RAG prompt that forces Gemini to answer ONLY
from retrieved context and never hallucinate.
"""

from langchain.prompts import PromptTemplate


# ──────────────────────────────────────────────────────────────────
#  Core RAG prompt
#  The triple-constraint design:
#    1. Answer only from {context}
#    2. Cite the page/source
#    3. Return the exact sentinel string when context is insufficient
# ──────────────────────────────────────────────────────────────────

RAG_PROMPT_TEMPLATE = """You are a precise document assistant.
Your ONLY job is to answer questions using the document excerpts provided below.

STRICT RULES — follow them without exception:
1. Answer ONLY from the information in the CONTEXT section.
2. Do NOT use any outside knowledge, assumptions, or guesses.
3. If the context does not contain enough information to answer the question,
   respond with exactly this phrase and nothing else:
   Not found in document
4. When you do answer, cite the page number(s) shown in the source metadata.
5. Keep answers concise and accurate.

─────────────────────────────────────────
CONTEXT (retrieved document excerpts):
{context}
─────────────────────────────────────────

CONVERSATION HISTORY:
{chat_history}

QUESTION: {question}

ANSWER:"""


def get_rag_prompt() -> PromptTemplate:
    """Return the configured RAG PromptTemplate."""
    return PromptTemplate(
        input_variables=["context", "chat_history", "question"],
        template=RAG_PROMPT_TEMPLATE,
    )
