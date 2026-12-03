# PDF RAG with OpenAI and Ollama

PDF question answering with LangChain, Chroma, and OpenAI-to-Ollama fallback. Loads a PDF, splits it into chunks, retrieves relevant passages, and generates an answer.

Tries OpenAI first, with local Ollama fallbacks:
- Embeddings: `text-embedding-3-small` → `nomic-embed-text:latest`
- Chat: `gpt-4o-mini` → `qwen2:7b`

## Setup

Requires Python 3.14+, uv, and Ollama running for local fallback.

```bash
uv sync
# Skip these downloads if the models are already installed.
ollama pull nomic-embed-text
ollama pull qwen2:7b
```

Create a `.env` file:

```dotenv
OPENAI_API_KEY=your_api_key
```

Place the PDF at `data/rag_vs_fine_tuning.pdf`, then run from this folder:

```bash
uv run python main.py
```

Edit the question in `main.py` to ask something else.

## Current limitations

- PDF path and question are hardcoded; no interactive input yet.
- Existing chunks are reused without checking whether the PDF changed or ingestion finished. Rebuilding requires manually resetting the relevant database.
- Embedding fallback only handles the initial OpenAI check, not failures during ingestion or retrieval.
- Ingestion selects the embedding provider again, so it could differ from the provider selected in `main()`.
- Answers have no explicit source citations or accuracy evaluation yet.

