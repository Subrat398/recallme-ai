# 🧠 RecallMe AI – Your Second Brain

**RecallMe AI** is a local-first, AI-powered personal memory assistant built with Python and Streamlit. Capture daily text notes, voice recordings, images (OCR), and PDF documents—browse analytics and daily summaries, search by meaning with semantic search, and ask natural-language questions grounded strictly in your saved memories.

> **Version 1.0 Scope:** Local single-user desktop/self-hosted application. No user accounts or authentication layer are included in v1.

---

## Key Features

- **Multimodal Memory Capture (`➕ Add Memory`):**
  - **Text Notes:** Save notes with title, category (with keyword-based suggestion), people, tags, and auto-generated concise summary.
  - **Voice / Audio (`WAV`, `MP3`, `M4A`):** Local speech-to-text transcription via OpenAI Whisper, editable transcript review, and saved audio file reference.
  - **Images (`PNG`, `JPG`, `JPEG`):** Local Tesseract OCR extraction for receipts, screenshots, and handwritten notes—without face/person recognition.
  - **PDF Documents (`PDF`):** Multi-page text extraction with `pypdf`, scanned-PDF detection warning, and chunked vector indexing.
- **Semantic Search (`🔍 Search Memories`):** Natural-language search powered by Sentence Transformers (`all-MiniLM-L6-v2`) and ChromaDB with category, source-type, relevance-threshold, and date filters.
- **Ask RecallMe AI (`💬 Ask RecallMe AI`):** Conversational RAG Q&A powered by Google Gemini (`google-genai`), grounded strictly in retrieved memories with title/date/excerpt citations, persistent SQLite `chat_history`, and exact fallback `"I couldn't find this information in your saved memories."`
- **Memory Dashboard (`📊 Dashboard`):** Accurate SQLite metrics across all 4 formats, category distribution chart, source-type breakdown, 14-day activity chart, and recent memories.
- **Daily Memory Summary (`📅 Daily Summary`):** 100% local deterministic summary of memories saved today or across a selected date/range, grouped by category.
- **Full Memory Management (`🗂️ All Memories`):** Filter by keyword, category, source type, or date range; edit title/content/extracted text/tags/category; or permanently delete memories (with confirmation, vector cleanup, and uploaded file cleanup).

---

## Architecture & Technology Stack

```text
Streamlit UI (app.py, components/)
        │
        ├──▶ Memory Service (services/memory_service.py) ──▶ SQLite (data/recallme.db)
        │         └──▶ Embedding Service (services/embedding_service.py) ──▶ ChromaDB (chroma_db/)
        │
        ├──▶ Multimodal Extractors (Local)
        │         ├── audio_service.py    (Whisper + ffmpeg)
        │         ├── ocr_service.py      (Tesseract + Pillow)
        │         └── document_service.py (PyPDF)
        │
        └──▶ RAG Service (services/rag_service.py)
                  ├── Semantic Retrieval (ChromaDB + SQLite)
                  ├── LLM Service (services/llm_service.py -> Google Gemini API)
                  └── Chat History (SQLite chat_history table)
```

- **Language:** Python 3.11+ (tested on macOS Apple Silicon with Python 3.12.2)
- **Frontend:** Streamlit (`>=1.68.0`)
- **Relational Database:** SQLite (`memories`, `tags`, `memory_tags`, `chat_history`)
- **Vector Store & Embeddings:** ChromaDB + Sentence Transformers (`all-MiniLM-L6-v2`)
- **LLM:** Google Gemini (`google-genai`)
- **Speech-to-Text / OCR / PDF:** `openai-whisper` + `ffmpeg`, `pytesseract` + `tesseract` + `Pillow`, `pypdf`
- **Data Processing & Config:** `pandas`, `python-dotenv`

---

## Project Folder Structure

```text
recallme-ai/
├── app.py                     # Main Streamlit entry point & page routing
├── requirements.txt           # Pinned compatible dependencies
├── .env.example               # Template for environment variables
├── .gitignore                 # Excludes .env, DBs, chroma_db/, uploads/, caches
├── README.md                  # Setup, architecture, usage & troubleshooting
├── database/
│   ├── db.py                  # SQLite connection helper & schema initialization
│   └── models.py              # Dataclasses (Memory, Tag, ChatMessage)
├── services/
│   ├── memory_service.py      # CRUD, filters, daily summary, activity & vector sync
│   ├── embedding_service.py   # Chunking, SentenceTransformer embeddings & ChromaDB
│   ├── llm_service.py         # Grounded Gemini API wrapper & error handling
│   ├── rag_service.py         # RAG workflow, source citations & chat_history CRUD
│   ├── audio_service.py       # Whisper transcription & audio validation
│   ├── ocr_service.py         # Tesseract OCR & image validation
│   └── document_service.py    # PyPDF extraction & scanned PDF detection
├── components/
│   ├── sidebar.py             # Sidebar navigation & live counters
│   ├── dashboard.py           # Dashboard metrics, charts & recent memories
│   ├── memory_cards.py        # Memory card with match badge, inline edit & delete
│   └── chat_interface.py      # Ask RecallMe AI chat UI & source citations
├── utils/
│   ├── config.py              # Environment config, paths & allowed extensions
│   └── helpers.py             # Text cleaning, upload validation, safe file storage
├── tests/
│   ├── test_phase1.py         # Phase 1 SQLite & text CRUD tests
│   ├── test_phase2.py         # Phase 2 embeddings & semantic search tests
│   ├── test_phase3.py         # Phase 3 RAG, grounding & chat history tests
│   ├── test_phase4.py         # Phase 4 audio, OCR, PDF & upload security tests
│   └── test_phase5.py         # Phase 5 dashboard, daily summary & E2E QA tests
├── data/                      # Local SQLite database (gitignored)
├── uploads/                   # Local audio/image/PDF uploads (gitignored)
└── chroma_db/                 # Persistent ChromaDB vector store (gitignored)
```

---

## Installation Instructions (macOS)

### 1. Install System Dependencies (FFmpeg & Tesseract)

```bash
brew install ffmpeg tesseract
```

Verify both binaries are available:
```bash
ffmpeg -version
tesseract --version
```

### 2. Set Up Python Environment & Install Packages

```bash
cd /Users/subratpradhan/.gemini/antigravity/scratch/recallme-ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` (never commit `.env` to Git):

```bash
cp .env.example .env
```

Edit `.env`:
```ini
APP_NAME=RecallMe AI – Your Second Brain
DATABASE_PATH=data/recallme.db
CHROMA_DB_PATH=chroma_db
UPLOADS_DIR=uploads
MAX_UPLOAD_SIZE_MB=25

LLM_PROVIDER=gemini
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

EMBEDDING_MODEL=all-MiniLM-L6-v2
WHISPER_MODEL=base
TESSERACT_CMD=
```

---

## How to Run the Application

```bash
cd /Users/subratpradhan/.gemini/antigravity/scratch/recallme-ai
streamlit run app.py
```

Open the local URL displayed in your terminal (default: `http://localhost:8501`).

Run the automated test suite:
```bash
python3 -m pytest -v
```

---

## How to Use RecallMe AI

1. **Text Notes (`➕ Add Memory` -> `📝 Text Note`):** Enter a title and note, optionally click **✨ Suggest Category from Note**, add people/tags, and click **💾 Save Memory**.
2. **Voice Recordings (`➕ Add Memory` -> `🎙️ Voice / Audio`):** Upload a `.wav`, `.mp3`, or `.m4a` file, click **🎙️ Transcribe Audio with Whisper**, review/edit the transcript, and click **💾 Save Audio Memory**.
3. **Images (`➕ Add Memory` -> `🖼️ Image (OCR)`):** Upload a `.png`, `.jpg`, or `.jpeg`, click **🔎 Extract Text (OCR)**, edit the extracted text if needed, enter people manually, and save.
4. **PDFs (`➕ Add Memory` -> `📄 PDF Document`):** Upload a `.pdf`, click **📄 Extract PDF Text**, review extracted text (if scanned/image-only, RecallMe AI warns that OCR may be required), and save.
5. **Semantic Search (`🔍 Search Memories`):** Enter natural-language queries (e.g., *"Which book did I want to purchase?"*) and filter by category, source type, minimum match score, or date range.
6. **Ask RecallMe AI (`💬 Ask RecallMe AI`):** Ask questions in chat. RecallMe AI retrieves relevant chunks from ChromaDB + SQLite and passes only those excerpts to Gemini, citing source titles, dates, and snippets—or responding `"I couldn't find this information in your saved memories."` if no match exists.
7. **Daily Summary (`📅 Daily Summary`):** View a local, category-grouped summary of memories saved today, on a single date, or across a date range.

---

## Privacy & Gemini API Usage

- **What stays strictly local:** SQLite (`data/recallme.db`), uploaded audio/image/PDF files (`uploads/`), ChromaDB vectors (`chroma_db/`), Sentence Transformers embeddings, Whisper transcription, Tesseract OCR, PyPDF extraction, and **Daily Summary** all run locally on your machine.
- **What leaves your machine:** When you submit a question in **Ask RecallMe AI** and relevant memories are found, the retrieved memory text excerpts (title, date, category, person, tags, summary, and content) plus your question are sent to the **Google Gemini API** using your configured `GEMINI_API_KEY`. Standard Gemini API usage/billing terms apply based on your Google AI account.
- **Single-user design:** Version 1 has no multi-user authentication; do not deploy directly to a public internet URL without adding authentication, HTTPS, and isolated per-user storage.

---

## Troubleshooting

- **`GEMINI_API_KEY is not configured`:** Ensure `.env` exists in the project root and contains a valid `GEMINI_API_KEY`.
- **`ffmpeg` not found during Whisper transcription:** Run `brew install ffmpeg` and restart your terminal/Streamlit process. RecallMe AI automatically checks `/opt/homebrew/bin` and `/usr/local/bin`.
- **`tesseract` not found during OCR:** Run `brew install tesseract`, or set `TESSERACT_CMD=/opt/homebrew/bin/tesseract` in `.env`.
- **First-run embedding or Whisper model delay:** On the first run, `all-MiniLM-L6-v2` (~90 MB) and Whisper `base` (~140 MB) download once and cache locally for subsequent offline use.
- **ChromaDB out of sync after manual DB changes:** Open **⚙️ Settings** and click **🔄 Rebuild Vector Index from SQLite**.
