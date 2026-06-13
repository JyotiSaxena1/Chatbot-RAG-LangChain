"""
app.py
──────
Streamlit UI for the RAG Chatbot.

Layout
──────
  ┌──────────────┬──────────────────────────────┐
  │  LEFT SIDEBAR│  MAIN CHAT AREA              │
  │  ─────────── │  ──────────────────────────  │
  │  PDF upload  │  Chat history                │
  │  Process btn │  User input box              │
  │  File list   │  Source chunks expander      │
  └──────────────┴──────────────────────────────┘

Run with:  streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import RAGPipeline
from utils import (
    save_uploaded_file,
    cleanup_temp_file,
    format_source_chunks,
    validate_pdf,
)

# ── Load .env so the API key is available ────────────────────────
load_dotenv()


# ─────────────────────────────────────────────────────────────────
#  Streamlit page configuration
# ─────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────
#  Custom CSS — clean dark-ish theme
# ─────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    /* Main background */
    .stApp { background-color: #0f1117; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #1a1d27; }

    /* Chat messages */
    .user-bubble {
        background: #1e3a5f;
        border-radius: 12px 12px 4px 12px;
        padding: 10px 14px;
        margin: 6px 0;
        max-width: 80%;
        margin-left: auto;
        color: #e8f0fe;
    }
    .assistant-bubble {
        background: #1e2535;
        border-left: 3px solid #4a9eff;
        border-radius: 4px 12px 12px 12px;
        padding: 10px 14px;
        margin: 6px 0;
        max-width: 80%;
        color: #d4e0f7;
    }
    .not-found {
        background: #2d1b1b;
        border-left: 3px solid #ff6b6b;
        border-radius: 4px 12px 12px 12px;
        padding: 10px 14px;
        margin: 6px 0;
        max-width: 80%;
        color: #ffb3b3;
    }

    /* Source citation pill */
    .source-pill {
        display: inline-block;
        background: #243040;
        border: 1px solid #3a5070;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 12px;
        color: #8ab4f8;
        margin: 2px;
    }

    /* Input box */
    .stTextInput > div > div > input {
        background-color: #1e2535;
        color: #e8f0fe;
        border: 1px solid #3a5070;
        border-radius: 8px;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #1a73e8, #0d47a1);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2196f3, #1565c0);
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────
#  Session state initialisation
# ─────────────────────────────────────────────────────────────────

def init_session_state() -> None:
    """Initialise all session-state keys on first run."""
    defaults = {
        "pipeline":      None,       # RAGPipeline instance
        "chat_history":  [],         # list of {"role": ..., "content": ...}
        "source_docs":   {},         # msg_index → list[Document]
        "processed_files": [],       # names of already-indexed PDFs
        "temp_paths":    [],         # temp file paths to clean up
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ─────────────────────────────────────────────────────────────────
#  Sidebar — PDF management
# ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📚 Document Manager")
    st.markdown("---")

    # ── File uploader ─────────────────────────────────────────────
    uploaded_files = st.file_uploader(
        "Upload PDF(s)",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload multiple PDFs. Each will be added to the same index.",
    )

    # ── Process button ────────────────────────────────────────────
    process_clicked = st.button("⚙️  Process Documents", use_container_width=True)

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        else:
            # Determine which files are genuinely new
            new_files = [
                f for f in uploaded_files
                if f.name not in st.session_state["processed_files"]
            ]

            if not new_files:
                st.info("All uploaded files are already indexed.")
            else:
                # Create pipeline on first use
                if st.session_state["pipeline"] is None:
                    try:
                        with st.spinner("Loading models (first run may take ~30 s)…"):
                            st.session_state["pipeline"] = RAGPipeline()
                    except EnvironmentError as err:
                        st.error(f"🔑 API key error:\n\n{err}")
                        st.stop()
                    except Exception as err:
                        st.error(f"Failed to initialise pipeline:\n\n{err}")
                        st.stop()

                pipeline: RAGPipeline = st.session_state["pipeline"]

                for uf in new_files:
                    valid, err_msg = validate_pdf(uf)
                    if not valid:
                        st.error(f"❌ {uf.name}: {err_msg}")
                        continue

                    tmp_path = save_uploaded_file(uf)
                    st.session_state["temp_paths"].append(tmp_path)

                    with st.spinner(f"Indexing **{uf.name}**…"):
                        try:
                            n_chunks = pipeline.add_pdf(tmp_path)
                            st.session_state["processed_files"].append(uf.name)
                            st.success(f"✅ {uf.name} — {n_chunks} chunks indexed")
                        except Exception as err:
                            st.error(f"❌ Failed to process {uf.name}:\n\n{err}")

    # ── Indexed documents list ─────────────────────────────────────
    if st.session_state["processed_files"]:
        st.markdown("---")
        st.markdown("**Indexed documents**")
        for name in st.session_state["processed_files"]:
            st.markdown(f"&nbsp;&nbsp;📄 {name}")

    # ── Clear chat button ─────────────────────────────────────────
    st.markdown("---")
    if st.button("🗑️  Clear Chat History", use_container_width=True):
        st.session_state["chat_history"] = []
        st.session_state["source_docs"]  = {}
        st.rerun()


# ─────────────────────────────────────────────────────────────────
#  Main area — header
# ─────────────────────────────────────────────────────────────────

st.markdown("# 📚 RAG Document Chatbot")
st.markdown(
    "Ask questions about your uploaded documents. "
    "Answers are grounded exclusively in the document content."
)
st.markdown("---")


# ─────────────────────────────────────────────────────────────────
#  Chat history display
# ─────────────────────────────────────────────────────────────────

chat_container = st.container()

with chat_container:
    for idx, msg in enumerate(st.session_state["chat_history"]):
        if msg["role"] == "user":
            st.markdown(
                f'<div class="user-bubble">🧑 {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            # Detect the "not found" sentinel and style it differently
            content = msg["content"]
            if "Not found in document" in content:
                st.markdown(
                    f'<div class="not-found">🤖 {content}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="assistant-bubble">🤖 {content}</div>',
                    unsafe_allow_html=True,
                )

            # Show source chunks in an expander beneath each answer
            if idx in st.session_state["source_docs"]:
                source_text = format_source_chunks(
                    st.session_state["source_docs"][idx]
                )
                with st.expander("📎 View source chunks", expanded=False):
                    st.markdown(source_text)


# ─────────────────────────────────────────────────────────────────
#  Chat input
# ─────────────────────────────────────────────────────────────────

# Guard: show input only when a document is ready
if not st.session_state["processed_files"]:
    st.info("👈 Upload and process a PDF using the sidebar to start chatting.")
else:
    user_input = st.chat_input(
        "Ask a question about your document…",
        key="chat_input",
    )

    if user_input and user_input.strip():
        question = user_input.strip()
        pipeline: RAGPipeline = st.session_state["pipeline"]

        # Append user message
        st.session_state["chat_history"].append(
            {"role": "user", "content": question}
        )

        # Build the (human, ai) tuple history for ConversationalRetrievalChain
        history_tuples = []
        history = st.session_state["chat_history"]
        for i in range(0, len(history) - 1, 2):
            if history[i]["role"] == "user" and i + 1 < len(history):
                history_tuples.append(
                    (history[i]["content"], history[i + 1]["content"])
                )

        # Query the pipeline
        with st.spinner("Searching document…"):
            try:
                answer, source_docs = pipeline.ask(question, history_tuples)
            except RuntimeError as err:
                answer      = f"Pipeline error: {err}"
                source_docs = []
            except Exception as err:
                answer      = f"Unexpected error: {err}"
                source_docs = []

        # Append assistant message
        assistant_idx = len(st.session_state["chat_history"])
        st.session_state["chat_history"].append(
            {"role": "assistant", "content": answer}
        )

        # Store source docs for the expander
        if source_docs:
            st.session_state["source_docs"][assistant_idx] = source_docs

        # Rerun to display the new messages
        st.rerun()
