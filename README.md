# RAG Search Engine

A command-line movie search project that combines keyword ranking, semantic search, and retrieval-augmented generation (RAG). It also includes image-based search, query enhancement, result reranking, and a small evaluation dataset.

## Features

- **Keyword search:** inverted index, term statistics, TF-IDF, and BM25.
- **Semantic search:** sentence-transformer embeddings for movie descriptions and description chunks.
- **Hybrid search:** combine BM25 and semantic results with weighted scoring or Reciprocal Rank Fusion (RRF).
- **Reranking and query enhancement:** optionally use OpenRouter models or a local cross-encoder.
- **RAG:** retrieve relevant movies and generate answers, summaries, or cited responses.
- **Image search:** compare an image with text embeddings of movie descriptions using a CLIP model.
- **Evaluation:** measure precision, recall, and F1 against the included golden dataset.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenRouter API key for LLM-powered features (query enhancement, LLM reranking, evaluation, and RAG)
- Locally available sentence-transformer models for semantic search and cross-encoder reranking. The semantic and cross-encoder implementations load their models in local-only mode.

## Installation

From the repository root, install the project dependencies:

```bash
uv sync
```

To use OpenRouter-backed commands, create a `.env` file in the repository root:

```dotenv
OPENROUTER_API_KEY=your_api_key
```

The `.env` file is ignored by Git. Some embedding models can use CUDA when available by setting `USE_CUDA=1`; otherwise, semantic search uses the CPU.

## Running the CLIs

The scripts import the project library as `lib`, and their data/cache paths are relative to the current directory. Run them from `cli/`:

```bash
cd cli
```

If installed with uv, prefix the examples below with `uv run`; otherwise use `python`.

### Hybrid search

Weighted fusion combines normalized BM25 and semantic scores:

```bash
python hybrid_search_cli.py weighted-search "British bear and marmalade" --alpha 0.5 --limit 5
```

RRF search can optionally enhance the query, rerank results, and evaluate them:

```bash
python hybrid_search_cli.py rrf-search "movie about a bear in London" \
  --enhance rewrite \
  --rerank-method cross_encoder \
  --limit 5
```

Enhancement choices are `spell`, `rewrite`, and `expand`. Reranking choices are `individual`, `batch`, and `cross_encoder`. The first two use OpenRouter; cross-encoder reranking requires the model to be available locally. Add `--evaluate` to ask the LLM to rate the returned results.

### Keyword search

Build the inverted index, then run BM25 search:

```bash
python keyword_search_cli.py build
python keyword_search_cli.py bm25search "dinosaur park" 5
```

The keyword CLI also provides `search`, `tf`, `idf`, `tfidf`, `bm25idf`, and `bm25tf` commands. Run `python keyword_search_cli.py --help` for details.

### Semantic search

```bash
python semantic_search_cli.py search "a police officer protects his family" --limit 5
python semantic_search_cli.py search-chunked "a bear who loves marmalade" --limit 5
```

Use `python semantic_search_cli.py --help` to see additional model verification, embedding, and chunking commands.

### RAG

These commands call the configured OpenRouter model:

```bash
python augmented_generation_cli.py question "Which movies are about friendship?" --limit 5
python augmented_generation_cli.py summarize "comedy movies about family" --limit 5
python augmented_generation_cli.py citations "What movies feature a talking bear?" --limit 5
```

The CLI also supports the `rag` command for a general answer.

### Image search

Search using the included sample image or another image file:

```bash
python multimodal_search_cli.py image-search ../data/paddington.jpeg --top-k 5
```

### Evaluation

Run the RRF evaluation against `data/golden_dataset.json`:

```bash
python evaluation_cli.py --limit 5
```

## Project layout

```text
cli/                 Command-line entry points and search/RAG implementation
cli/lib/             Search, embedding, reranking, and generation modules
data/movies.json     Movie records used for search
data/golden_dataset.json
                     Queries and expected relevant movie titles for evaluation
data/stopwords.txt   Stopwords used by keyword search
data/paddington.jpeg Sample image for image search
cache/               Generated indexes, embeddings, and metadata
```

Search data is loaded from `data/` relative to the current working directory. Generated indexes and embeddings are stored in `cache/` and are not tracked by Git. The first run may need to build the keyword index and generate embeddings; these artifacts are reused on subsequent runs.

## Created by

This README was created by the AI assistant.