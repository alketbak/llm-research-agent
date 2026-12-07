import inspect
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

import main
import reference_finder

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeLLM:
    """Stands in for reference_finder.llm: records calls, returns a reply."""

    def __init__(self, reply=""):
        self.reply = reply
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.reply)


class KeywordEmbedder:
    """Stands in for the sentence-transformers model.

    Each text becomes a vector of keyword counts, so cosine similarities
    (and therefore the ranking) are easy to work out by hand.
    """

    def __init__(self, keywords):
        self.keywords = keywords

    def encode(self, texts):
        return np.array(
            [[text.lower().count(k) for k in self.keywords] for text in texts],
            dtype=float,
        )


def paper(pid, abstract="An abstract.", doi="10.1000/x", **extra):
    """A paper record in the shape the Semantic Scholar search API returns."""
    record = {
        "paperId": pid,
        "title": f"Paper {pid}",
        "abstract": abstract,
        "externalIds": {"DOI": doi} if doi else {},
        "authors": [],
        "year": 2024,
        "citationCount": 0,
    }
    record.update(extra)
    return record


@pytest.fixture
def fake_llm(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(reference_finder, "llm", llm)
    return llm


@pytest.fixture
def fake_scholar(monkeypatch):
    """Map each search term to the papers Semantic Scholar returns for it."""
    calls = []
    results = {}

    def search(query, limit=20):
        calls.append(query)
        return results.get(query, [])

    monkeypatch.setattr(reference_finder, "_search_semantic_scholar", search)
    return SimpleNamespace(calls=calls, results=results)


@pytest.fixture
def fake_model(monkeypatch):
    model = KeywordEmbedder(["solid", "battery", "football"])
    monkeypatch.setattr(reference_finder, "_get_model", lambda: model)
    return model


@pytest.fixture
def client():
    return TestClient(main.app)


# --- reference_finder ---

def test_extract_search_terms_strips_blanks_and_caps_at_five(fake_llm):
    fake_llm.reply = "\n  term a \n\nterm b\nterm c\nterm d\nterm e\nterm f\n"

    terms = reference_finder._extract_search_terms("some claim")

    assert terms == ["term a", "term b", "term c", "term d", "term e"]


def test_find_references_filters_dedupes_and_ranks(fake_llm, fake_scholar, fake_model):
    fake_llm.reply = "term one\nterm two"
    long_abstract = "Solid-state battery design. " + "x" * 300
    fake_scholar.results["term one"] = [
        paper(
            "p1",
            long_abstract,
            title="Best match",
            authors=[{"name": "A. Author"}, {"name": "B. Author"}],
            year=2023,
            citationCount=42,
        ),
        paper("no-doi", "solid battery", doi=None),
        paper("no-abstract", None),
    ]
    fake_scholar.results["term two"] = [
        paper("p1", long_abstract),  # same paper found again
        paper("p2", "Battery recycling."),
        paper("p3", "Football tactics."),
    ]

    results = reference_finder.find_references("solid battery", num_results=2)

    assert fake_scholar.calls == ["term one", "term two"]
    # Papers without a DOI or abstract are dropped, p1 appears once, and the
    # unrelated p3 is ranked last and cut by num_results=2.
    assert [r["title"] for r in results] == ["Best match", "Paper p2"]
    top = results[0]
    assert top["authors"] == ["A. Author", "B. Author"]
    assert top["year"] == 2023
    assert top["citation_count"] == 42
    assert top["doi_url"] == "https://doi.org/10.1000/x"
    assert top["abstract_snippet"] == long_abstract[:200]
    assert top["relevance_score"] == 1.0
    assert results[1]["relevance_score"] == round(1 / 2 ** 0.5, 4)


def test_find_references_returns_empty_without_loading_model(
    fake_llm, fake_scholar, monkeypatch
):
    fake_llm.reply = "term"
    fake_scholar.results["term"] = [paper("no-doi", doi=None)]

    def fail():
        raise AssertionError("the model should not be loaded")

    monkeypatch.setattr(reference_finder, "_get_model", fail)

    assert reference_finder.find_references("claim") == []


def test_semantic_scholar_request_and_parsing(monkeypatch):
    seen = {}

    def fake_get(url, params=None, timeout=None):
        seen.update(url=url, params=params, timeout=timeout)
        return httpx.Response(
            200, json={"data": [{"paperId": "p1"}]}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(reference_finder.httpx, "get", fake_get)

    assert reference_finder._search_semantic_scholar("solid-state batteries") == [
        {"paperId": "p1"}
    ]
    assert seen["url"] == reference_finder.SEMANTIC_SCHOLAR_URL
    assert seen["params"] == {
        "query": "solid-state batteries",
        "limit": 20,
        "fields": reference_finder.FIELDS,
    }


@pytest.mark.parametrize(
    "outcome, expected_in_log",
    [("connection error", "connection refused"), ("rate limited", "429")],
)
def test_semantic_scholar_failure_is_logged_and_skipped(
    monkeypatch, caplog, outcome, expected_in_log
):
    def fake_get(url, **kwargs):
        if outcome == "connection error":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(429, request=httpx.Request("GET", url))

    monkeypatch.setattr(reference_finder.httpx, "get", fake_get)
    caplog.set_level(logging.WARNING, logger="reference_finder")

    assert reference_finder._search_semantic_scholar("solid-state batteries") == []

    messages = [
        r.getMessage() for r in caplog.records if r.name == "reference_finder"
    ]
    assert len(messages) == 1
    assert "solid-state batteries" in messages[0]
    assert expected_in_log in messages[0]


def test_app_import_does_not_load_pytorch_or_the_model():
    # Runs in a fresh interpreter so earlier imports in this process don't count.
    env = {
        **os.environ,
        "GROQ_API_KEY": "test-groq-key",
        "TAVILY_API_KEY": "test-tavily-key",
        "PYTHON_DOTENV_DISABLED": "1",
    }
    script = (
        "import json, sys, main; "
        "print(json.dumps({m: m in sys.modules "
        "for m in ('torch', 'sentence_transformers')}))"
    )

    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert loaded == {"torch": False, "sentence_transformers": False}


# --- /find-references ---

@pytest.mark.parametrize(
    "payload",
    [
        {"claim": "   "},
        {"claim": "a claim", "num_results": 0},
        {"claim": "a claim", "num_results": 21},
    ],
)
def test_find_references_rejects_bad_input(client, payload):
    response = client.post("/find-references", json=payload)

    assert response.status_code == 400


def test_find_references_returns_503_without_groq_key(client, monkeypatch):
    monkeypatch.setattr(main, "GROQ_API_KEY", "")

    response = client.post("/find-references", json={"claim": "a claim"})

    assert response.status_code == 503


def test_find_references_returns_404_when_nothing_is_found(client, monkeypatch):
    monkeypatch.setattr(main, "find_references", lambda claim, num_results: [])

    response = client.post("/find-references", json={"claim": "a claim"})

    assert response.status_code == 404


def test_find_references_returns_results(client, monkeypatch):
    found = {
        "title": "A paper",
        "authors": ["A. Author"],
        "year": 2024,
        "abstract_snippet": "We show that...",
        "citation_count": 7,
        "doi_url": "https://doi.org/10.1000/x",
        "relevance_score": 0.8123,
    }
    received = {}

    def fake_find_references(claim, num_results):
        received.update(claim=claim, num_results=num_results)
        return [found]

    monkeypatch.setattr(main, "find_references", fake_find_references)

    response = client.post(
        "/find-references",
        json={"claim": "LLMs can predict startup success", "num_results": 3},
    )

    assert response.status_code == 200
    assert response.json() == {
        "claim": "LLMs can predict startup success",
        "results": [found],
    }
    assert received == {"claim": "LLMs can predict startup success", "num_results": 3}


def test_find_references_endpoint_is_sync():
    # FastAPI runs sync endpoints in a worker thread. An async def here would
    # run the blocking LLM, HTTP and embedding calls on the event loop and
    # stall every other request until they finish.
    assert not inspect.iscoroutinefunction(main.find_references_endpoint)
