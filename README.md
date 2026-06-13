# 📚 RAG Chatbot — LangChain + FAISS + Gemini + Streamlit

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that answers questions
**exclusively** from your own uploaded PDF documents.  
Built with LangChain, FAISS, HuggingFace local embeddings, and Google Gemini.

---

## ✨ Features

| Feature | Detail |
|---|---|
| 📄 Multi-PDF support | Upload and query multiple PDFs simultaneously |
| 🔒 Hallucination guard | Returns *"Not found in document"* when context is absent |
| 💬 Conversation memory | Remembers the last 5 Q&A turns |
| 📎 Source citations | Expander shows the exact retrieved chunks + page numbers |
| 🏠 Local embeddings | `sentence-transformers/all-MiniLM-L6-v2` — no API cost |
| ⚡ Free LLM | Google Gemini 1.5 Flash via free-tier API |
| 🖥️ Streamlit UI | Clean dark-themed chat interface |

---

## 🗂️ Folder Structure

```
rag_chatbot/
│
├── app.py               ← Streamlit UI — run this file
├── rag_pipeline.py      ← Core RAG engine (load → split → embed → retrieve → generate)
├── prompt_template.py   ← Strict no-hallucination prompt
├── utils.py             ← Helper functions (file I/O, formatting, validation)
│
├── requirements.txt     ← Python dependencies
├── .env.example         ← Copy this to .env and add your API key
├── .env                 ← Your actual secrets (git-ignored)
└── README.md            ← This file
```

---

## 🚀 Quick Start (Windows / VS Code)

### 1. Clone / download the project

```bash
# Option A — git
git clone https://github.com/your-username/rag-chatbot.git
cd rag-chatbot

# Option B — just unzip the folder and open it in VS Code
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> First install downloads the `sentence-transformers` model (~90 MB). Do it once.

### 4. Get a free Gemini API key

1. Go to <https://aistudio.google.com/app/apikey>
2. Sign in with your Google account
3. Click **"Create API Key"** — it's free, no credit card needed

### 5. Configure your API key

```bash
copy .env.example .env          # Windows
# cp .env.example .env          # macOS / Linux
```

Open `.env` and replace the placeholder:

```
GOOGLE_API_KEY=AIza...your_actual_key_here
```

### 6. Run the app

```bash
streamlit run app.py
```

Your browser opens automatically at `http://localhost:8501`.

---

## 💬 How to Use

1. **Upload** — Click *"Browse files"* in the sidebar → select a PDF
2. **Process** — Click **⚙️ Process Documents**  
   *(first run downloads the embedding model — ~30 seconds)*
3. **Chat** — Type your question in the input box at the bottom
4. **Inspect** — Click **📎 View source chunks** under any answer to see exactly
   which parts of the document were used

---

## 🧪 Testing — 5 Sample Questions

Use any textbook or policy document PDF. Here is how to verify grounding:

| # | Question type | What to verify |
|---|---|---|
| 1 | **Factual** — "What is the definition of X?" | Answer matches a sentence in the PDF verbatim |
| 2 | **Numerical** — "How many Y are listed?" | Count them in the source chunks expander |
| 3 | **Section-specific** — "What does Chapter 3 say about Z?" | Expander shows chunks from that chapter |
| 4 | **Out-of-scope** — "What happened in the news today?" | Must return *"Not found in document"* |
| 5 | **Follow-up** — Ask Q1, then ask "Can you elaborate?" | Answer should still reference the document |

---

## 🔧 Configuration

Edit the constants at the top of `rag_pipeline.py`:

```python
EMBEDDING_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL     = "gemini-1.5-flash"
CHUNK_SIZE       = 1000   # characters
CHUNK_OVERLAP    = 200    # characters
TOP_K            = 5      # chunks to retrieve per question
MEMORY_WINDOW    = 5      # past turns to remember
```

---

## 📁 File-by-File Explanation

### `app.py`
The Streamlit front-end.  
- Renders the sidebar (file upload, process button, file list)
- Renders the chat history with colour-coded bubbles
- Calls `RAGPipeline.ask()` on each user message
- Shows source chunks in expanders

### `rag_pipeline.py`
The RAG engine.  
- `add_pdf(path)` — loads, splits, embeds, stores in FAISS
- `ask(question, history)` — retrieves + generates via `ConversationalRetrievalChain`
- Supports incremental addition of PDFs via `FAISS.merge_from()`

### `prompt_template.py`
A strict `PromptTemplate` that:
- Injects the retrieved context blocks
- Injects the conversation history
- Explicitly forbids hallucination
- Instructs the model to return `"Not found in document"` when needed

### `utils.py`
Pure helper functions — no LangChain imports:
- `save_uploaded_file()` — persists Streamlit's in-memory buffer to disk
- `format_source_chunks()` — pretty-prints retrieved chunks for display
- `build_chat_history_string()` — serialises history for the prompt
- `validate_pdf()` — size + extension checks

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `GOOGLE_API_KEY is not set` | Add your key to `.env` (see Step 4) |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` inside the venv |
| First run is slow | Normal — downloading the embedding model once (~90 MB) |
| Empty answer / errors | Check the Streamlit terminal for the full traceback |
| PDF has no selectable text | Scanned PDFs need OCR pre-processing (out of scope) |

---

## 📄 License

MIT — free for personal and commercial use.
