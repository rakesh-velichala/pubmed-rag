# PubMed RAG System

A production-quality Retrieval-Augmented Generation (RAG) system for medical literature, built on the PubMedQA dataset. Ask natural language questions about medical research and get grounded, cited answers from real PubMed abstracts.

## Architecture

```
User Question
     │
     ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  BGE-small  │────▶│  FAISS Index │────▶│   Reranker   │
│  Embedding  │     │  (10K chunks)│     │(Cross-Encoder)│
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                │
                                         Top 5 chunks
                                                │
                                    ┌───────────▼──────────┐
                                    │   LLM Generation     │
                                    │ (Ollama / OpenAI)    │
                                    └───────────┬──────────┘
                                                │
                                    Answer with citations
```

## Key Features

- **Dual LLM support** — Ollama (Llama 3.2 3B, free/local) or OpenAI (GPT-3.5-turbo)
- **Multiple retrieval strategies** — Dense, Hybrid (RRF), and custom Augmented retrieval
- **Cross-encoder reranker** — improves context precision from 0.88 to 1.00
- **Relevance threshold** — 0.75 cosine similarity cutoff prevents hallucination on unanswerable queries (100% out-of-corpus rejection)
- **RAGAS evaluation** — systematic comparison of 6 retrieval/generation configurations
- **FastAPI + Streamlit UI** — production-ready API with a polished frontend

## Dataset

**PubMedQA** — a biomedical question answering dataset from real PubMed abstracts.

- **Corpus:** 9,325 papers (1K labeled + 8.3K unlabeled) → 10,000 chunks
- **Chunking strategy:** Document-level — each abstract (sections + summary) becomes one chunk. Only 8% of docs exceed the 512-token embedding limit and require splitting.
- **Evaluation:** 30 custom natural-language questions (18 in-corpus, 12 out-of-corpus)

The question field (paper title) is stored as metadata only, not in the chunk text — this prevents inflated retrieval scores from near-exact title matching during evaluation.

## Evaluation Results

### Best Configuration: Dense + Reranker + GPT-3.5-turbo

| Metric | Score |
|--------|:-----:|
| Faithfulness | 0.89 |
| Answer Relevancy | 0.93 |
| Context Precision | 0.97 |
| Threshold Accuracy | 86% |
| Out-of-corpus rejection | 100% |

### Comparison of All Approaches

| # | Retrieval | Reranker | LLM | Accuracy | Faithfulness | Relevancy | Precision |
|---|-----------|:--------:|-----|:--------:|:------------:|:---------:|:---------:|
| 1 | Dense | No | Llama 3.2 3B | 86% | 0.85 | 0.87 | 0.88 |
| 2 | Hybrid (RRF) | No | Llama 3.2 3B | 76% | 0.84 | 0.85 | 0.94 |
| 3 | Hybrid (RRF) | Yes | Llama 3.2 3B | 80% | 0.83 | 0.79 | 0.94 |
| 4 | Dense | Yes | Llama 3.2 3B | 86% | 0.84 | 0.67 | 0.98 |
| 5 | Augmented* | Yes | Llama 3.2 3B | **90%** | 0.76 | 0.52 | 0.89 |
| 6 | Dense | Yes | GPT-3.5-turbo | 86% | **0.89** | **0.93** | 0.97 |

*\*Augmented retrieval: a custom approach using dense retrieval as primary, with top-2 BM25 results added as a safety net for keyword matches that dense embeddings miss.*

### Key Insights

1. **LLM quality is the main bottleneck** — switching from Llama 3.2 3B to GPT-3.5-turbo improved answer relevancy by +0.26 (0.67 → 0.93) and faithfulness by +0.05 (0.84 → 0.89), with the same retrieval pipeline
2. **Reranker improves precision significantly** — cross-encoder pushes context precision from 0.88 to 0.97-0.98, ensuring only relevant chunks reach the LLM
3. **Hybrid search (RRF) hurt overall accuracy** — it reshuffled rankings and pushed relevant chunks below the cosine threshold, though it helped on specific keyword-dependent queries (e.g., medical abbreviations like "OSA" for "sleep apnea")
4. **Out-of-corpus rejection was perfect (100%)** across all configurations — the 0.75 cosine threshold reliably prevents hallucination on irrelevant queries
5. **Medical abbreviations are a retrieval failure mode** — dense embeddings and BM25 both struggle when queries use full terms ("sleep apnea") but relevant chunks use abbreviations ("OSA"). Query expansion or medical-specific embeddings would address this
6. **Prompt engineering matters** — initial prompts were too strict, causing GPT-3.5 to reject valid medical context that used different terminology (e.g., "neural tube defects" for "birth defects"). Adjusting the prompt to handle medical terminology variations recovered these cases

### Known Limitations & Future Improvements

- **Query expansion** — automatically expand medical abbreviations and synonyms to improve retrieval recall
- **Medical-specific embeddings** — models like PubMedBERT or BioLinkBERT handle domain terminology better than general-purpose BGE-small
- **Larger corpus** — 10K papers is a small subset; scaling to 60K+ would improve coverage but requires faster embedding infrastructure
- **Evaluation scale** — 30 custom questions provide directional insights; 100+ would give tighter statistical confidence

## Project Structure

```
├── config/
│   └── settings.py               # Central config via pydantic-settings
├── src/
│   ├── models/schemas.py         # Pydantic models (Document, Chunk, QueryResult)
│   ├── ingestion/
│   │   ├── loader.py             # Load PubMedQA from HuggingFace
│   │   ├── cleaner.py            # Text normalization
│   │   └── chunker.py            # Document-level chunking
│   ├── embedding/
│   │   └── embedder.py           # BGE-small-en-v1.5 embedding
│   ├── vectorstore/
│   │   ├── base.py               # Abstract interface (swappable)
│   │   ├── faiss_store.py        # FAISS implementation
│   │   └── metadata.py           # JSONL metadata sidecar
│   ├── retrieval/
│   │   ├── dense.py              # Dense (vector) retrieval
│   │   ├── sparse.py             # BM25 keyword retrieval
│   │   ├── hybrid.py             # Reciprocal Rank Fusion
│   │   ├── augmented.py          # Dense-first + BM25 safety net
│   │   └── reranker.py           # Cross-encoder reranker
│   ├── generation/
│   │   ├── ollama_provider.py    # Ollama (local, free)
│   │   ├── openai_provider.py    # OpenAI API
│   │   └── prompts.py            # Prompt templates
│   ├── pipeline/
│   │   └── rag.py                # Pipeline orchestrator + factory
│   └── evaluation/
│       ├── logger.py             # Query logging
│       └── evaluator.py          # RAGAS evaluation
├── api/
│   ├── main.py                   # FastAPI app
│   └── routes.py                 # /query, /health endpoints
├── ui/
│   └── app.py                    # Streamlit frontend
├── scripts/
│   ├── ingest.py                 # Data ingestion pipeline
│   ├── evaluate.py               # Run RAGAS evaluation
│   └── query_cli.py              # Interactive CLI
└── data/
    ├── custom_eval_questions_10k.json
    └── eval_*.json               # Evaluation results
```

## Setup & Installation

### Prerequisites

- Python 3.11+
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
- [Ollama](https://ollama.ai/) (for local LLM, optional)

### 1. Create environment and install dependencies

```bash
conda create -n pubmed-rag python=3.11 -y
conda activate pubmed-rag
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your settings:
#   - Set OPENAI_API_KEY if using OpenAI
#   - Set LLM_PROVIDER to "ollama" or "openai"
#   - Set RETRIEVAL_MODE to "dense", "hybrid", or "augmented"
```

### 3. Install Ollama (optional, for free local LLM)

```bash
brew install ollama
ollama pull llama3.2:3b
ollama serve  # run in a separate terminal
```

### 4. Ingest data and build index

```bash
# Quick start with 1K labeled docs (~2 min)
python -m scripts.ingest --labeled-only

# Full corpus up to 30K docs (progressive saving every 5K)
python -m scripts.ingest --max-docs 30000

# Resume if interrupted
python -m scripts.ingest --max-docs 30000 --resume
```

### 5. Run the application

```bash
# Option A: Interactive CLI
python -m scripts.query_cli

# Option B: API + UI
uvicorn api.main:app --port 8000          # terminal 1
streamlit run ui/app.py                    # terminal 2
# Open http://localhost:8501
```

### 6. Run evaluation

```bash
# Requires OPENAI_API_KEY for RAGAS judge
python -m scripts.evaluate --sample-size 20
```

## Configuration

All settings are in `.env` (see `.env.example` for reference):

| Setting | Options | Default |
|---------|---------|---------|
| `LLM_PROVIDER` | `ollama`, `openai` | `ollama` |
| `RETRIEVAL_MODE` | `dense`, `hybrid`, `augmented` | `dense` |
| `USE_RERANKER` | `true`, `false` | `true` |
| `TOP_K` | 1-15 | 5 |
| `RELEVANCE_THRESHOLD` | 0.0-1.0 | 0.75 |

## Example Queries

```
> Does physical education improve movement skills in children?
Based on the provided context, a study evaluated the impact of PE lessons
on fundamental movement skills (FMSs) in children... [PubID: 25868118]

> What are the latest treatments for COVID-19?
No relevant articles were found in the database for this question.
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Embeddings | BGE-small-en-v1.5 (sentence-transformers) |
| Vector Store | FAISS (IndexFlatIP, cosine similarity) |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM (local) | Llama 3.2 3B via Ollama |
| LLM (cloud) | GPT-3.5-turbo via OpenAI |
| Evaluation | RAGAS (GPT-4o-mini judge) |
| API | FastAPI |
| UI | Streamlit |
| Config | pydantic-settings |

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| No LangChain | Hand-rolled ABCs show understanding; avoids dependency bloat |
| Ollama via raw httpx | 2-endpoint API, ~30 lines, no version churn |
| Document-level chunking | PubMed abstracts are short (avg 345 tokens) — splitting loses context |
| Question excluded from chunks | Prevents inflated retrieval scores during evaluation |
| Cosine threshold before reranker | Reranker uses different score scale; filter on cosine first |
| Separate eval LLM from generation LLM | Avoids self-evaluation bias in RAGAS metrics |
