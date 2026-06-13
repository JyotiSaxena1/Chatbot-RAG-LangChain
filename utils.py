"""
utils.py
────────
Helper functions used across the project:
  - Saving uploaded PDFs to a temp path
  - Formatting retrieved source chunks for display
  - Building a readable chat-history string for the prompt
  - Simple logging helpers
"""

import os
import tempfile
import logging
from typing import List

from langchain.schema import Document


# ── Logging setup ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── File helpers ─────────────────────────────────────────────────

def save_uploaded_file(uploaded_file) -> str:
    """
    Write a Streamlit UploadedFile to a temporary path on disk
    and return that path.

    Streamlit's UploadedFile is an in-memory buffer; PyPDFLoader
    needs a real file path, so we persist it here.
    """
    suffix = os.path.splitext(uploaded_file.name)[-1]  # e.g. ".pdf"
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix
    ) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    logger.info("Saved '%s' → temp path: %s", uploaded_file.name, tmp_path)
    return tmp_path


def cleanup_temp_file(path: str) -> None:
    """Delete a temporary file if it still exists."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
            logger.info("Cleaned up temp file: %s", path)
    except OSError as exc:
        logger.warning("Could not remove temp file %s: %s", path, exc)


# ── Source-chunk formatting ───────────────────────────────────────

def format_source_chunks(docs: List[Document]) -> str:
    """
    Convert a list of retrieved Document chunks into a readable
    string that is shown in the Streamlit expander.

    Each chunk shows:
      - Chunk index
      - Source file name
      - Page number (if available in metadata)
      - First 400 characters of the chunk content
    """
    if not docs:
        return "No source chunks retrieved."

    lines: List[str] = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown")
        page   = doc.metadata.get("page", "?")
        # Show only a preview to keep the UI tidy
        preview = doc.page_content[:400].strip().replace("\n", " ")
        if len(doc.page_content) > 400:
            preview += "…"

        lines.append(
            f"**Chunk {i}** | 📄 `{os.path.basename(source)}` | Page {page}\n"
            f"> {preview}"
        )

    return "\n\n".join(lines)


# ── Chat-history formatting ───────────────────────────────────────

def build_chat_history_string(
    messages: List[dict], max_turns: int = 5
) -> str:
    """
    Convert the last `max_turns` pairs of messages into a plain-text
    conversation string that is injected into the prompt.

    Each entry in `messages` is expected to be:
        {"role": "user" | "assistant", "content": "..."}
    """
    if not messages:
        return "No previous conversation."

    # Keep only the most recent turns to avoid bloating the context window
    recent = messages[-(max_turns * 2):]

    lines: List[str] = []
    for msg in recent:
        role = "Human" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")

    return "\n".join(lines)


# ── Validation helpers ────────────────────────────────────────────

def validate_pdf(uploaded_file) -> tuple[bool, str]:
    """
    Basic validation before processing:
      - Check the file extension
      - Check the file is not empty
    Returns (is_valid, error_message).
    """
    if uploaded_file is None:
        return False, "No file uploaded."

    name = uploaded_file.name.lower()
    if not name.endswith(".pdf"):
        return False, f"Expected a .pdf file, got '{uploaded_file.name}'."

    if uploaded_file.size == 0:
        return False, "The uploaded file appears to be empty."

    if uploaded_file.size > 50 * 1024 * 1024:  # 50 MB guard
        return False, "File exceeds the 50 MB limit."

    return True, ""
