
---
title: LLM Research Agent
emoji: 🔍
colorFrom: green
colorTo: blue
sdk: docker
pinned: false
---

# LLM Research Agent

A FastAPI service that turns a research topic into a structured markdown report with a list of sources, built with LangGraph, Groq (Llama 3.1 8B) and Tavily web search. It also has a chat endpoint that can search the web and remembers earlier turns within a session.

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

## API

| Endpoint | Method | Request body | Response |
|---|---|---|---|
| `/research` | POST | `{"topic": "..."}` | `{"topic", "report", "sources": [{"title", "url"}]}` |
| `/chat` | POST | `{"message": "...", "session_id": "..."}` (`session_id` optional) | `{"response", "session_id"}` |
| `/health` | GET | none | `{"status": "healthy"}` |

`/research` returns 400 for an empty topic, and `/chat` returns 400 for an empty message. Both return 503 if `GROQ_API_KEY` or `TAVILY_API_KEY` is not set.

Example (use `http://localhost:8000` instead when running locally):

```bash
curl -X POST https://alketbak-llm-research-agent.hf.space/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "solid-state batteries"}'
```

## Local setup

Requires Python 3.11 or newer (the Docker image uses 3.11). `requirements.txt` pins exact versions of the direct dependencies. You need API keys for [Groq](https://console.groq.com/keys) and [Tavily](https://tavily.com).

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

Both keys must be set before the app starts, because they are read once at startup. If one is missing, the app still starts, but `/research` and `/chat` return 503 until you set it and restart the server. The interactive docs are then at http://localhost:8000/docs.

## Tests

```bash
pip install -r requirements-dev.txt && pytest
```

The tests mock the LLM and Tavily, so they make no network calls and need no API keys.

## Limitations

- **Chat memory is not persistent.** History lives in process memory, so it is lost when the server restarts and is not shared between workers or replicas.
- **Searches run sequentially**, and response time has not been benchmarked.
- **Reports are based on search snippets, summarised by an 8B model.** Check important claims against the linked sources.
- **No authentication or rate limiting** on the API.
- **Source titles come from the last segment of each URL**, not from the page's actual title.

## Tech stack

- **LangGraph**: the research pipeline and the chat agent graph
- **Groq**: LLM inference with Llama 3.1 8B (`llama-3.1-8b-instant`)
- **Tavily**: web search API, called through the `langchain-tavily` integration
- **FastAPI**: the HTTP API
- **Docker**: container image for the Hugging Face Space (port 7860)
- **pytest**: tests
