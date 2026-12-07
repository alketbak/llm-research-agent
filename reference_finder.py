import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from agent import llm

_model = SentenceTransformer("all-MiniLM-L6-v2")

SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "title,authors,year,abstract,externalIds,citationCount"


def _extract_search_terms(claim: str) -> list[str]:
    response = llm.invoke([
        SystemMessage(content=(
            "You are a research assistant. Extract 3-5 key academic search terms "
            "from the given claim. Return ONLY the terms, one per line, no numbering or bullets."
        )),
        HumanMessage(content=claim),
    ])
    terms = [t.strip() for t in response.content.strip().split("\n") if t.strip()]
    return terms[:5]


def _search_semantic_scholar(query: str, limit: int = 20) -> list[dict]:
    try:
        resp = httpx.get(
            SEMANTIC_SCHOLAR_URL,
            params={"query": query, "limit": limit, "fields": FIELDS},
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json().get("data", [])
    except Exception:
        return []


def _doi_url(paper: dict) -> str | None:
    doi = (paper.get("externalIds") or {}).get("DOI")
    if doi:
        return f"https://doi.org/{doi}"
    return None


def find_references(claim: str, num_results: int = 5) -> list[dict]:
    terms = _extract_search_terms(claim)

    seen_ids = set()
    candidates = []
    for term in terms:
        for paper in _search_semantic_scholar(term):
            pid = paper.get("paperId")
            abstract = paper.get("abstract") or ""
            url = _doi_url(paper)
            if not pid or pid in seen_ids or not abstract or not url:
                continue
            seen_ids.add(pid)
            candidates.append(paper)

    if not candidates:
        return []

    claim_vec = _model.encode([claim])
    abstracts = [p["abstract"] for p in candidates]
    paper_vecs = _model.encode(abstracts)
    scores = cosine_similarity(claim_vec, paper_vecs)[0]

    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)

    results = []
    for score, paper in ranked[:num_results]:
        authors = [a.get("name", "") for a in (paper.get("authors") or [])]
        results.append({
            "title": paper.get("title", ""),
            "authors": authors,
            "year": paper.get("year"),
            "abstract_snippet": paper["abstract"][:200],
            "citation_count": paper.get("citationCount", 0),
            "doi_url": _doi_url(paper),
            "relevance_score": round(float(score), 4),
        })

    return results
