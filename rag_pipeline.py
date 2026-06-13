"""
rag_pipeline.py
───────────────
The core RAG (Retrieval-Augmented Generation) engine.

Pipeline stages
───────────────
  1. Load      — PyPDFLoader reads pages from a PDF file
  2. Split     — RecursiveCharacterTextSplitter chunks the pages
  3. Embed     — HuggingFaceEmbeddings encodes chunks locally
  4. Store     — FAISS builds an in-memory vector index
  5. Retrieve  — FAISS similarity search returns top-k chunks
  6. Generate  — Gemini answers strictly from retrieved context

Public interface
────────────────
  RAGPipeline(pdf_path)   — build the pipeline for one or more PDFs
  pipeline.ask(question, history)  — returns (answer, source_docs)
  pipeline.add_pdf(pdf_path)       — add another PDF to the same index
"""

import os
import logging
from typing import List, Tuple

from dotenv import load_dotenv

# LangChain document loaders & splitters
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Local embeddings — runs entirely offline via sentence-transformers
from langchain_community.embeddings import HuggingFaceEmbeddings

# FAISS vector store
from langchain_community.vectorstores import FAISS

# Google Gemini LLM
from langchain_google_genai import ChatGoogleGenerativeAI

# LangChain chain + memory
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory

from langchain.schema import Document

from prompt_template import get_rag_prompt
from utils import logger


# ── Load environment variables (.env file) ───────────────────────
load_dotenv()


# ─────────────────────────────────────────────────────────────────
#  Configuration constants — change these to tune the pipeline
# ─────────────────────────────────────────────────────────────────

EMBEDDING_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"  # free, local
GEMINI_MODEL     = "gemini-1.5-flash"                         # free-tier Gemini
CHUNK_SIZE       = 1000   # characters per chunk
CHUNK_OVERLAP    = 200    # overlap between consecutive chunks
TOP_K            = 5      # number of chunks to retrieve per question
MEMORY_WINDOW    = 5      # how many past Q&A pairs to keep in memory


# ─────────────────────────────────────────────────────────────────
#  RAGPipeline class
# ─────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Encapsulates the entire RAG pipeline.

    Usage
    -----
    pipeline = RAGPipeline()
    pipeline.add_pdf("/path/to/file.pdf")
    answer, sources = pipeline.ask("What is the main topic?")
    """

    def __init__(self) -> None:
        self._validate_api_key()

        # Step 3 — initialise the local embedding model once
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},   # change to "cuda" if GPU available
            encode_kwargs={"normalize_embeddings": True},
        )

        # Step 5 — initialise Gemini LLM
        logger.info("Initialising Gemini model: %s", GEMINI_MODEL)
        self.llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.1,          # low temp = more factual, less creative
            convert_system_message_to_human=True,
        )

        # Internal state — populated when PDFs are added
        self.vector_store: FAISS | None = None
        self.chain: ConversationalRetrievalChain | None = None
        self.loaded_files: List[str] = []

        # Step 1+2 helpers
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        logger.info("RAGPipeline initialised ✓")

    # ── Public API ────────────────────────────────────────────────

    def add_pdf(self, pdf_path: str) -> int:
        """
        Load a PDF, chunk it, and add the embeddings to the FAISS index.
        Can be called multiple times to support multiple PDFs.

        Returns the number of chunks added.
        """
        logger.info("Processing PDF: %s", pdf_path)

        # Step 1 — Load
        documents = self._load_pdf(pdf_path)
        if not documents:
            raise ValueError(f"Could not extract any text from: {pdf_path}")

        # Step 2 — Split
        chunks = self.splitter.split_documents(documents)
        logger.info("Split into %d chunks", len(chunks))

        # Step 3+4 — Embed & Store
        if self.vector_store is None:
            # First PDF — create the FAISS index from scratch
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
            logger.info("Created new FAISS index with %d vectors", len(chunks))
        else:
            # Additional PDF — merge into existing index
            new_store = FAISS.from_documents(chunks, self.embeddings)
            self.vector_store.merge_from(new_store)
            logger.info("Merged %d new vectors into existing index", len(chunks))

        self.loaded_files.append(pdf_path)

        # Step 5+6 — (re)build the retrieval chain
        self._build_chain()

        return len(chunks)

    def ask(
        self,
        question: str,
        chat_history: List[Tuple[str, str]] | None = None,
    ) -> Tuple[str, List[Document]]:
        """
        Ask a question against the indexed documents.

        Parameters
        ----------
        question     : the user's question
        chat_history : list of (human_msg, ai_msg) tuples for context

        Returns
        -------
        (answer_string, list_of_source_Documents)
        """
        if self.chain is None or self.vector_store is None:
            raise RuntimeError("No PDFs have been processed yet.")

        history = chat_history or []
        logger.info("Question: %s", question)

        result = self.chain.invoke(
            {"question": question, "chat_history": history}
        )

        answer      = result.get("answer", "Not found in document")
        source_docs = result.get("source_documents", [])

        logger.info("Answer preview: %s…", answer[:80])
        return answer, source_docs

    @property
    def is_ready(self) -> bool:
        """True when at least one PDF has been indexed."""
        return self.vector_store is not None and self.chain is not None

    # ── Private helpers ───────────────────────────────────────────

    def _load_pdf(self, pdf_path: str) -> List[Document]:
        """Use PyPDFLoader to extract pages from a PDF."""
        loader = PyPDFLoader(pdf_path)
        pages  = loader.load()
        logger.info("Loaded %d page(s) from %s", len(pages), pdf_path)
        return pages

    def _build_chain(self) -> None:
        """
        (Re)build the ConversationalRetrievalChain after the vector
        store changes.  Called every time a new PDF is added.
        """
        # Step 5 — configure the retriever
        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": TOP_K},
        )

        # Conversation memory — keeps last N turns
        memory = ConversationBufferWindowMemory(
            k=MEMORY_WINDOW,
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        )

        # Step 6 — wire everything together
        self.chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=memory,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": get_rag_prompt()},
            verbose=False,
        )
        logger.info("ConversationalRetrievalChain (re)built ✓")

    @staticmethod
    def _validate_api_key() -> None:
        """Fail fast if the Gemini API key is missing."""
        key = os.getenv("GOOGLE_API_KEY", "")
        if not key or key == "your_google_gemini_api_key_here":
            raise EnvironmentError(
                "GOOGLE_API_KEY is not set.\n"
                "Copy .env.example → .env and add your key from "
                "https://aistudio.google.com/app/apikey"
            )
