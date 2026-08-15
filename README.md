# Chunk-Grader

# Chat with your PDF — Self-RAG Edition

A Streamlit app that lets you upload a PDF and ask questions about it, powered by **Retrieval-Augmented Generation (RAG)** with an added **self-grading step** (a lightweight "Self-RAG" pattern) that filters out irrelevant retrieved chunks before they reach the answering model.

Instead of blindly stuffing the top-k retrieved chunks into the prompt, this app asks an LLM to **grade each chunk for relevance** to the user's question first, and only passes the chunks that pass the grade. This reduces noise in the context window and produces more focused answers.

---

## How it works

```
PDF Upload
    │
    ▼
Text Extraction (PyMuPDF)
    │
    ▼
Chunking (fixed-size, overlapping)
    │
    ▼
Embedding (Sentence-Transformers) + Storage (ChromaDB)
    │
    ▼
User asks a question
    │
    ▼
Vector Retrieval (top-k similar chunks)
    │
    ▼
Relevance Grading (Groq LLM judges each chunk: YES / NO)
    │
    ▼
Answer Generation (Groq LLM, using only graded-relevant chunks)
    │
    ▼
Answer shown in Streamlit UI
```

### Pipeline stages

1. **Extraction** — The uploaded PDF is read page-by-page using PyMuPDF (`fitz`) and concatenated into a single text string.
2. **Chunking** — The text is split into overlapping fixed-size chunks (500 characters, 50-character overlap) so context isn't lost at chunk boundaries.
3. **Embedding & Storage** — Each chunk is embedded using the `all-MiniLM-L6-v2` sentence-transformer model and stored in a local ChromaDB collection.
4. **Retrieval** — When a question is asked, it's embedded the same way and the top 5 most similar chunks are retrieved from ChromaDB.
5. **Grading (Self-RAG step)** — Each retrieved chunk is sent to a Groq-hosted LLM (`openai/gpt-oss-120b`) along with the question, and the model replies `YES` or `NO` depending on whether the chunk is actually useful for answering. Only `YES` chunks are kept. If every chunk gets rejected, the app falls back to using all originally retrieved chunks (so the user never gets an empty answer).
6. **Answer Generation** — The surviving chunks are joined into a context block and passed to the LLM one more time, with instructions to answer using *only* that context.

---

## Tech stack

| Component | Purpose |
|---|---|
| [Streamlit](https://streamlit.io/) | Web UI |
| [PyMuPDF (fitz)](https://pymupdf.readthedocs.io/) | PDF text extraction |
| [ChromaDB](https://www.trychroma.com/) | Local vector database |
| [Sentence-Transformers](https://www.sbert.net/) | Text embeddings (`all-MiniLM-L6-v2`) |
| [Groq](https://groq.com/) | Fast LLM inference (chunk grading + answering) |

---

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
```

### 2. Set your Groq API key

Get a free key from [console.groq.com](https://console.groq.com/), then set it as an environment variable instead of hardcoding it in the script:

```bash
export GROQ_API_KEY="your-key-here"        # macOS/Linux
setx GROQ_API_KEY "your-key-here"          # Windows
```

> ⚠️ The original script hardcodes `Groq(api_key="")`. Before pushing to GitHub, change this line to:
> ```python
> import os
> groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
> ```
> Never commit a real API key to a public repository.

### 3. Fix the embedding model device

The script currently pins the embedding model to Apple Silicon:
```python
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="mps",
    local_files_only=True
)
```
`device="mps"` only works on Mac with Apple Silicon, and `local_files_only=True` requires the model to already be cached locally. For a portable, first-run-friendly version, use:
```python
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
```
Sentence-Transformers will auto-detect CPU/GPU and download the model on first run.

### 4. Run the app

```bash
streamlit run chunk_grader.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`), upload a PDF, and start asking questions.

---

## Project structure

```
.
├── chunk_grader.py     # Main application (Streamlit app + RAG + grading pipeline)
├── requirements.txt    # Python dependencies
└── README.md           # You are here
```

---

## Known limitations / ideas for improvement

- **Grading adds latency and API calls.** Each retrieved chunk triggers one extra LLM call before the final answer — fine for small `top_k`, but doesn't scale to very large `top_k` without batching.
- **No persistent database isolation.** `store_chunks()` deletes and recreates the same ChromaDB collection (`pdf_chunks`) every time a new PDF is uploaded, so only one PDF can be indexed at a time. A per-session or per-file collection name would allow multiple documents.
- **Fixed-size chunking** splits purely by character count, which can cut sentences or paragraphs mid-way. A sentence-aware or semantic chunker would improve retrieval quality.
- **No chat history** — each question is answered independently; there's no conversational memory across turns.
- **API key handling** — move the Groq key to an environment variable / `.env` file (see above) before publishing.

---



