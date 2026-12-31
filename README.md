# LangChain RAG Playground

Small, self-contained scripts to learn RAG (Retrieval-Augmented Generation) with LangChain:
loading, chunking, embeddings, vector stores, retrieval, full RAG pipelines, and production concerns.
Each script tries one idea and prints what happens.


## Motivation

### Why build a RAG?

Companies have the answers, but they are lost in thousands of pages. They are also spread across many departments and places: emails, shared folders, PDFs, different programs. People search in many places, or ask colleagues and wait. A RAG brings these documents together, finds the right text and gives it to a model, which writes the answer.

- **Less time:** people ask a question, instead of searching in files.
- **Lower cost:** fewer hours of work and fewer mistakes.
- **Trust:** every answer can show its source.
- **Knowledge stays:** when an experienced person leaves, the documents still answer.

### Why a RAG and not just a giant model?

Models like GPT, Claude and Gemini know a lot, but they do not know a company's private documents.

- **Private data:** contracts, prices, profits and procedures are not on the internet, so the model never learned them.
- **Safety:** the documents stay in our own database. The model sees only the few pieces it needs. With local models, nothing leaves the company.
- **Access:** we can limit which documents each user sees.
- **Fresh data:** when a document changes, we can update the database. No new training.
- **Cost and speed:** we send a few pages, not thousands, in every question.

For a few small files, we do not need a RAG. A normal chat with a big model is enough.

### Where can it help?

| Who | Example question | What they gain |
|---|---|---|
| Technicians | "What does error E47 mean on this machine?" | Faster repairs |
| Shipping companies | "Who pays for the delay in this contract?" | Fewer hours in contracts |
| Law and accounting firms | "Did we have a similar case before?" | Less search in old files |
| Finance companies | "What does the new rule ask from us?" | Fewer mistakes and fines |
| Hotel groups | "What is our procedure for a late cancellation?" | Faster training of new staff |


## Contents

- [Setup](#setup)
- [Run](#run)
- [Project structure](#project-structure)
- [Future experiments](#future-experiments)
- [Sources](#sources)


## Setup

1. Install [uv](https://docs.astral.sh/uv/).
2. Create and activate a virtual environment:

   ```
   uv venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```
   uv pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root:

   ```
   OPENAI_API_KEY=...
   ANTHROPIC_API_KEY=...              # only for check_setup.py
   LANGSMITH_API_KEY=...              # only for the production/ scripts
   LANGSMITH_TRACING=false            # scripts that trace turn it on themselves
   LANGSMITH_PROJECT=langchain-rag-playground
   SUPABASE_DATABASE_URL=postgresql+psycopg://...   # optional, for the Supabase scripts
   ```

   Never commit `.env` (it is already in `.gitignore`).

   **Note:** `pyproject.toml`, `.python-version`, `.gitignore` and the `src/` layout were first created with `uv init`. You don't need to run it again after cloning.


## Run

From the project root, run any script with:

```
uv run src/langchain_rag_playground/<folder>/<file>.py
```

Start with `uv run src/langchain_rag_playground/check_setup.py` to check packages and API keys.
Each script's docstring says what it does. Most scripts have several demos; pick one by
uncommenting it at the bottom of the file.

Most scripts call the OpenAI API (gpt-4o-mini, text-embedding-3-small), so each run costs
a little money (usually less than a cent).


## Project structure

Suggested learning order, top to bottom:

| Folder | What it covers |
|---|---|
| `check_setup.py` | Package versions and one test call to OpenAI and Anthropic |
| `loading/` | Load .txt and .pdf files into LangChain Documents |
| `embeddings/` | Chat vs embedding models, similarity, embedding cache |
| `chunking/` | Text splitters, recursive vs semantic chunking, a smart chunker with fallback |
| `vector_stores/` | Chroma (search, scores, metadata filters) and Supabase pgvector |
| `retrieval/` | Hybrid search (BM25 + vectors with RRF), parent-document, compression, multi-query |
| `rag/` | A basic RAG pipeline with sources, and a RAG service on Supabase |
| `production/` | Token budget, caching, JSON logs and metrics, LangSmith tracing |

Other folders:

- `docs/`: PDF notes (basic RAG, loaders, failures and fixes, advanced techniques, production) and sample files used by the scripts
- `data/`: local Chroma databases created by the scripts (not committed)


## Future experiments

- Load mixed files (PDF, Word, HTML), including scanned pages and tables, from different sources (shared folders, emails, web pages).
- Build a small eval set (questions + expected answers) and measure retrieval and answer quality.
- Test retrieval in Greek vs English with multilingual embedding models.
- Add access control, so users only find documents they are allowed to see.
- Try local, open models for chat and embeddings (Ollama, Hugging Face) and compare with OpenAI.
- Update the index when documents change, without rebuilding everything.
- Agentic RAG with LangGraph: let the model decide when to retrieve and rewrite bad queries.


## Sources

- [LangChain](https://python.langchain.com/)
- [LangSmith](https://docs.langchain.com/langsmith/observability)
- [Chroma](https://docs.trychroma.com/)
- [Supabase pgvector](https://supabase.com/docs/guides/database/extensions/pgvector)
- Production RAG tutorial (pdichone): [Part 1](https://github.com/pdichone/production-course-main-code/tree/main), [Part 2](https://github.com/pdichone/fcc-production-rag-part-6), [Video](https://www.youtube.com/watch?v=mHxLXzYjQRE)
- RAG from Scratch (LangChain): [Code](https://github.com/langchain-ai/rag-from-scratch), [Video](https://www.youtube.com/watch?v=sVcwVQRHIc8)
- My RAG course notes: [agent-labs](https://github.com/GiX007/agent-labs#rag-course), from [Retrieval Augmented Generation (RAG), DeepLearning.AI](https://www.deeplearning.ai/courses/retrieval-augmented-generation)