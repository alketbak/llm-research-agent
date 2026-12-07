import json
import logging
import os
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import MemorySaver

import agent
import main

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeLLM:
    """Stands in for agent.llm: records every call and returns a fixed reply."""

    def __init__(self, reply=""):
        self.reply = reply
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.reply)


class ToolCallingFakeLLM:
    """Stands in for agent.llm in the chat graph: returns scripted messages."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return self.responses.pop(0)


def result(url, content="snippet"):
    return {"url": url, "content": content}


def tavily_response(*results):
    """The dict shape TavilySearch.invoke returns on success."""
    return {"query": "q", "results": list(results)}


@pytest.fixture
def fake_llm(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(agent, "llm", llm)
    return llm


@pytest.fixture
def fake_search(monkeypatch):
    search = MagicMock()
    monkeypatch.setattr(agent, "tavily_search", search)
    return search


@pytest.fixture
def tavily_api(monkeypatch):
    """Keep the real TavilySearch tool and replace only its HTTP call.

    Map each query to a response dict, or to an exception to raise.
    """
    calls = []
    responses = {}

    def raw_results(self, query, **kwargs):
        calls.append(query)
        outcome = responses[query]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(
        type(agent.tavily_search.api_wrapper), "raw_results", raw_results
    )
    return SimpleNamespace(calls=calls, responses=responses)


@pytest.fixture
def client():
    return TestClient(main.app)


# --- generate_queries ---

def test_generate_queries_parses_strips_and_caps_at_three(fake_llm):
    fake_llm.reply = "\n  query one  \n\nquery two\n   \nquery three\nquery four\n"

    out = agent.generate_queries({"topic": "solid-state batteries"})

    assert out == {"search_queries": ["query one", "query two", "query three"]}
    assert len(fake_llm.calls) == 1


# --- search_web ---

def test_search_web_deduplicates_by_url_across_queries(fake_search):
    fake_search.invoke.side_effect = [
        tavily_response(result("https://a.example"), result("https://b.example")),
        tavily_response(
            result("https://b.example", "duplicate"), result("https://c.example")
        ),
    ]

    out = agent.search_web({"topic": "t", "search_queries": ["q1", "q2"]})

    urls = [r["url"] for r in out["search_results"]]
    assert urls == ["https://a.example", "https://b.example", "https://c.example"]
    # The first occurrence of a URL wins.
    assert out["search_results"][1]["content"] == "snippet"


def test_search_web_calls_tavily_once_per_query_in_order(fake_search):
    fake_search.invoke.return_value = tavily_response()

    agent.search_web({"topic": "t", "search_queries": ["q1", "q2", "q3"]})

    assert fake_search.invoke.call_args_list == [call("q1"), call("q2"), call("q3")]


def test_search_web_survives_failing_query_and_logs_it(fake_search, caplog):
    def invoke(query):
        if query == "bad query":
            raise RuntimeError("tavily timeout")
        return tavily_response(result(f"https://{query}.example"))

    fake_search.invoke.side_effect = invoke
    caplog.set_level(logging.WARNING, logger="agent")

    out = agent.search_web(
        {"topic": "t", "search_queries": ["good1", "bad query", "good2"]}
    )

    urls = [r["url"] for r in out["search_results"]]
    assert urls == ["https://good1.example", "https://good2.example"]

    failures = [
        r for r in caplog.records
        if r.name == "agent" and r.levelno == logging.WARNING
    ]
    assert len(failures) == 1
    assert "bad query" in failures[0].getMessage()
    assert "tavily timeout" in failures[0].getMessage()


def test_search_web_treats_error_response_as_failed_query(fake_search, caplog):
    # TavilySearch returns {"error": exc} instead of raising on API errors.
    fake_search.invoke.side_effect = [
        {"error": ConnectionError("network down")},
        tavily_response(result("https://ok.example")),
    ]
    caplog.set_level(logging.WARNING, logger="agent")

    out = agent.search_web({"topic": "t", "search_queries": ["broken", "fine"]})

    assert [r["url"] for r in out["search_results"]] == ["https://ok.example"]
    warnings = [
        r.getMessage() for r in caplog.records
        if r.name == "agent" and r.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "broken" in warnings[0]
    assert "network down" in warnings[0]


def test_search_web_with_real_tavily_tool(tavily_api, caplog):
    tavily_api.responses.update({
        "hits": tavily_response(result("https://a.example", "A")),
        "no hits": {"query": "no hits", "results": []},
        "api down": ConnectionError("network down"),
    })
    caplog.set_level(logging.WARNING, logger="agent")

    out = agent.search_web(
        {"topic": "t", "search_queries": ["hits", "no hits", "api down"]}
    )

    assert [r["url"] for r in out["search_results"]] == ["https://a.example"]
    assert tavily_api.calls == ["hits", "no hits", "api down"]
    warnings = [
        r.getMessage() for r in caplog.records
        if r.name == "agent" and r.levelno == logging.WARNING
    ]
    assert len(warnings) == 2
    # Zero results: TavilySearch returns a message string, not a dict.
    assert "No search results found for 'no hits'" in warnings[0]
    # API error: TavilySearch returns {"error": exc}.
    assert "network down" in warnings[1]


def test_search_web_logs_error_and_returns_empty_when_all_queries_fail(
    fake_search, caplog
):
    fake_search.invoke.side_effect = RuntimeError("service down")
    caplog.set_level(logging.WARNING, logger="agent")

    out = agent.search_web({"topic": "quantum dots", "search_queries": ["q1", "q2"]})

    assert out == {"search_results": []}
    errors = [
        r for r in caplog.records
        if r.name == "agent" and r.levelno == logging.ERROR
    ]
    assert len(errors) == 1
    assert "quantum dots" in errors[0].getMessage()


# --- synthesize_report ---

def test_synthesize_report_returns_report_and_sources(fake_llm):
    fake_llm.reply = "## Summary\nGenerated report"
    state = {
        "topic": "t",
        "search_results": [
            result("https://example.com/articles/first-post", "UNIQUE-SNIPPET-ONE"),
            result("https://example.org/", "UNIQUE-SNIPPET-TWO"),
        ],
    }

    out = agent.synthesize_report(state)

    assert out["report"] == "## Summary\nGenerated report"
    assert out["sources"] == [
        {"title": "first-post", "url": "https://example.com/articles/first-post"},
        # A trailing slash leaves an empty last segment, so the URL is the title.
        {"title": "https://example.org/", "url": "https://example.org/"},
    ]

    assert len(fake_llm.calls) == 1
    prompt = fake_llm.calls[0][-1].content
    assert "UNIQUE-SNIPPET-ONE" in prompt
    assert "UNIQUE-SNIPPET-TWO" in prompt


def test_synthesize_report_skips_llm_when_there_are_no_results(fake_llm):
    out = agent.synthesize_report({"topic": "t", "search_results": []})

    assert fake_llm.calls == []
    assert out["sources"] == []
    assert out["report"]


# --- API ---

def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_research_rejects_whitespace_topic(client):
    response = client.post("/research", json={"topic": "   "})

    assert response.status_code == 400


def test_chat_rejects_empty_message(client):
    response = client.post("/chat", json={"message": ""})

    assert response.status_code == 400


@pytest.mark.parametrize(
    "path, payload",
    [
        ("/research", {"topic": "anything"}),
        ("/chat", {"message": "hello"}),
    ],
)
def test_endpoints_return_503_without_groq_key(client, monkeypatch, path, payload):
    monkeypatch.setattr(main, "GROQ_API_KEY", "")

    response = client.post(path, json=payload)

    assert response.status_code == 503


@pytest.mark.parametrize("how", ["unset", "empty"])
@pytest.mark.parametrize("missing_key", ["GROQ_API_KEY", "TAVILY_API_KEY"])
def test_app_starts_and_returns_503_when_a_key_is_missing(missing_key, how):
    # Runs in a fresh interpreter because agent reads the keys at import time.
    # "unset" is what a missing Hugging Face secret looks like; the old code
    # crashed on startup in that case. PYTHON_DOTENV_DISABLED keeps a local
    # .env from filling the key back in.
    env = {
        **os.environ,
        "GROQ_API_KEY": "test-groq-key",
        "TAVILY_API_KEY": "test-tavily-key",
        "PYTHON_DOTENV_DISABLED": "1",
    }
    if how == "unset":
        del env[missing_key]
    else:
        env[missing_key] = ""
    script = textwrap.dedent("""
        import json
        from fastapi.testclient import TestClient
        import main

        client = TestClient(main.app)
        health = client.get("/health")
        research = client.post("/research", json={"topic": "x"})
        chat = client.post("/chat", json={"message": "x"})
        print(json.dumps({
            "health": health.status_code,
            "research": [research.status_code, research.json()["detail"]],
            "chat": [chat.status_code, chat.json()["detail"]],
        }))
    """)

    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    expected = [503, f"{missing_key} not configured"]
    assert out == {"health": 200, "research": expected, "chat": expected}


def test_research_returns_pipeline_result(client, monkeypatch):
    received = {}

    async def fake_ainvoke(state, *args, **kwargs):
        received["state"] = state
        return {
            "report": "Mocked report",
            "sources": [{"title": "page", "url": "https://example.com/page"}],
        }

    monkeypatch.setattr(main.research_agent, "ainvoke", fake_ainvoke, raising=False)

    response = client.post("/research", json={"topic": "graph neural networks"})

    assert response.status_code == 200
    assert response.json() == {
        "topic": "graph neural networks",
        "report": "Mocked report",
        "sources": [{"title": "page", "url": "https://example.com/page"}],
    }
    assert received["state"]["topic"] == "graph neural networks"


def test_chat_creates_session_id_when_missing(client, monkeypatch):
    received = {}

    async def fake_ainvoke(inputs, config=None, **kwargs):
        received["config"] = config
        return {"messages": [AIMessage(content="Mocked answer")]}

    monkeypatch.setattr(main.chat_agent, "ainvoke", fake_ainvoke, raising=False)

    response = client.post("/chat", json={"message": "hello"})

    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "Mocked answer"
    uuid.UUID(body["session_id"])  # raises if not a valid UUID
    assert received["config"] == {"configurable": {"thread_id": body["session_id"]}}


# --- Chat graph ---

def test_chat_graph_passes_zero_results_to_llm_instead_of_failing(
    tavily_api, monkeypatch
):
    # The old TavilySearchResults returned [] for no hits. TavilySearch reports
    # it as an error message instead; the chat graph must hand that to the LLM
    # as an error ToolMessage rather than fail the request.
    tavily_api.responses["obscure topic"] = {"query": "obscure topic", "results": []}
    fake = ToolCallingFakeLLM([
        AIMessage(
            content="",
            tool_calls=[{
                "name": "tavily_search",
                "args": {"query": "obscure topic"},
                "id": "call-1",
            }],
        ),
        AIMessage(content="I could not find anything."),
    ])
    monkeypatch.setattr(agent, "llm", fake)

    graph = agent.build_chat_graph()
    out = graph.invoke(
        {"messages": [HumanMessage(content="tell me about obscure topic")]},
        config={"configurable": {"thread_id": str(uuid.uuid4())}},
    )

    tool_message = out["messages"][2]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.status == "error"
    assert "No search results found" in tool_message.content
    assert out["messages"][-1].content == "I could not find anything."
    assert tool_message in fake.calls[1]


def test_tavily_tool_config():
    tool = agent.tavily_search
    assert isinstance(tool, TavilySearch)
    assert tool.max_results == 3
    assert tool.include_answer is False
    assert tool.include_raw_content is False
    # The chat prompt must refer to the tool by its real name.
    assert tool.name in agent.CHAT_SYSTEM_PROMPT


# --- Memory ---

def test_chat_memory_is_in_process_memory_saver():
    # Documents a known limitation: chat history lives in an in-memory
    # MemorySaver, so it is lost on restart and not shared between workers.
    assert isinstance(agent.memory, MemorySaver)
