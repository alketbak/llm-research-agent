
---
title: LLM Research Agent
emoji: 🔍
colorFrom: green
colorTo: blue
sdk: docker
pinned: false
---

# LLM Research Agent

A FastAPI service that turns a research topic into a structured markdown report with a list of sources, built with LangGraph, Groq (Llama 3.1 8B) and Tavily web search. It also has a chat endpoint that can search the web and remembers earlier turns within a session, and a reference finder that looks up academic papers related to a claim on Semantic Scholar and ranks them by embedding similarity.

I built it as a side project alongside my bachelor thesis, "Predicting Startup Success Using LLMs" ([arXiv:2601.16568](https://arxiv.org/abs/2601.16568)).

## Live demo

| | |
|---|---|
| **Interactive docs** | https://alketbak-llm-research-agent.hf.space/docs |
| **Health check** | https://alketbak-llm-research-agent.hf.space/health |

The demo runs on a free Hugging Face Space, so the first request after the Space has been idle can be slow while it wakes up.

## How it works

### `/research`: a 3-node LangGraph pipeline

1. **generate_queries**: the LLM turns the topic into up to 3 search queries.
2. **search_web**: runs one Tavily search per query, one after another, with up to 3 results each. A query that fails is skipped and logged. Results are deduplicated by URL.
3. **synthesize_report**: the LLM is prompted to write a markdown report (summary, key findings, detailed analysis, conclusion) from the Tavily result snippets, not the full pages. If no results came back, it returns a short notice instead of calling the LLM.

### `/chat`: tool-using agent with per-session history

The chat agent is a LangGraph graph in which the LLM can call Tavily search (up to 3 results) when it decides it needs to. Conversation history is stored per `session_id` in LangGraph's `MemorySaver`, which lives in the server process's memory. Send the `session_id` from a previous response to continue that conversation, or leave it out to start a new one.

### `/find-references`: academic papers related to a claim

1. **Search terms**: the LLM extracts up to 5 academic search terms from the claim.
2. **Semantic Scholar search**: each term is searched with the [Semantic Scholar](https://www.semanticscholar.org/product/api) Graph API, one after another, for up to 20 papers per term. A search that fails (for example because of rate limiting) is skipped and logged.
3. **Filtering**: papers without an abstract or a DOI are dropped, and a paper found by several terms is kept once.
4. **Ranking**: the claim and each remaining abstract are embedded with the `all-MiniLM-L6-v2` [sentence-transformers](https://www.sbert.net/) model, and the papers are ranked by cosine similarity to the claim.

The response lists the top `num_results` papers (default 5) with title, authors, year, the first 200 characters of the abstract, citation count, DOI link and the similarity score. The LLM only writes the search terms. Every paper returned is a real Semantic Scholar record with a DOI, so the endpoint can't invent references.

The embedding model is loaded on the first `/find-references` request, not at startup. The Docker image already contains it; a local install downloads it on that first request.

## API

| Endpoint | Method | Request body | Response |
|---|---|---|---|
| `/research` | POST | `{"topic": "..."}` | `{"topic", "report", "sources": [{"title", "url"}]}` |
| `/chat` | POST | `{"message": "...", "session_id": "..."}` (`session_id` optional) | `{"response", "session_id"}` |
| `/find-references` | POST | `{"claim": "...", "num_results": 5}` (`num_results` optional, 1–20) | `{"claim", "results": [{"title", "authors", "year", "abstract_snippet", "citation_count", "doi_url", "relevance_score"}]}` |
| `/health` | GET | none | `{"status": "healthy"}` |

`/research` returns 400 for an empty topic, and `/chat` returns 400 for an empty message. Both return 503 if `GROQ_API_KEY` or `TAVILY_API_KEY` is not set.

`/find-references` returns 400 for an empty claim or a `num_results` outside 1–20, and 503 if `GROQ_API_KEY` is not set (it doesn't use Tavily). It returns 404 if no paper with an abstract and a DOI was found.

Examples (use `http://localhost:8000` instead when running locally):

```bash
curl -X POST https://alketbak-llm-research-agent.hf.space/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "solid-state batteries"}'
```

```bash
curl -X POST https://alketbak-llm-research-agent.hf.space/find-references \
  -H "Content-Type: application/json" \
  -d '{"claim": "Large language models can predict startup success from founder descriptions", "num_results": 3}'
```

## Local setup

Requires Python 3.11 or newer (the Docker image uses 3.11). `requirements.txt` pins exact versions of the direct dependencies. It includes PyTorch, which sentence-transformers needs, so the install is a large download. You need API keys for [Groq](https://console.groq.com/keys) and [Tavily](https://tavily.com). Semantic Scholar is called without a key.

```bash
git clone https://github.com/alketbak/llm-research-agent.git
cd llm-research-agent
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=your-key-here" >> .env
echo "TAVILY_API_KEY=your-key-here" >> .env
uvicorn main:app --reload
```

Both keys must be set before the app starts, because they are read once at startup. If one is missing, the app still starts, but the endpoints that need it return 503 until you set it and restart the server. The interactive docs are then at http://localhost:8000/docs.

## Tests

```bash
pip install -r requirements-dev.txt && pytest
```

The tests replace the LLM, Tavily, Semantic Scholar and the embedding model with fakes, so they make no network calls and need no API keys.

## Limitations

- **Chat memory is not persistent.** History lives in process memory, so it is lost when the server restarts and is not shared between workers or replicas.
- **Searches run sequentially** (Tavily in `/research`, Semantic Scholar in `/find-references`), and response time has not been benchmarked.
- **Reports are based on search snippets, summarised by an 8B model.** Check important claims against the linked sources.
- **Source titles in `/research` come from the last segment of each URL**, not from the page's actual title.
- **A high relevance score in `/find-references` means similar topic, not support.** A paper can score highly and still disagree with the claim. Read the papers before citing them.
- **`/find-references` only compares abstracts**, not full texts, and never returns papers that lack an abstract or a DOI in Semantic Scholar.
- **Semantic Scholar is called without an API key** and often rate-limits such requests (HTTP 429). Failed searches are skipped and logged, so you may get fewer results, or a 404 even though matching papers exist.
- **Long abstracts are cut off before embedding.** The model reads at most 256 tokens of each abstract.
- **No authentication or rate limiting** on the API.

## Tech stack

- **LangGraph**: the research pipeline and the chat agent graph
- **Groq**: LLM inference with Llama 3.1 8B (`llama-3.1-8b-instant`)
- **Tavily**: web search API, called through the `langchain-tavily` integration
- **Semantic Scholar Graph API**: paper search for `/find-references`, called with httpx
- **sentence-transformers** (`all-MiniLM-L6-v2`) and **scikit-learn**: abstract embeddings and cosine-similarity ranking
- **FastAPI**: the HTTP API
- **Docker**: container image for the Hugging Face Space (port 7860), with CPU-only PyTorch and the embedding model built in
- **pytest**: tests
