import uuid
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from agent import GROQ_API_KEY, TAVILY_API_KEY, chat_agent, research_agent
from reference_finder import find_references

app = FastAPI(
    title="LLM Research Agent",
    description="Research agent powered by LangGraph, Groq, and Tavily",
    version="1.0.0",
)


def _check_keys():
    if not GROQ_API_KEY:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY not configured")
    if not TAVILY_API_KEY:
        raise HTTPException(status_code=503, detail="TAVILY_API_KEY not configured")


# --- Request / Response models ---

class ResearchRequest(BaseModel):
    topic: str


class ResearchResponse(BaseModel):
    topic: str
    report: str
    sources: List[dict]


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str


class FindReferencesRequest(BaseModel):
    claim: str
    num_results: int = 5


class PaperResult(BaseModel):
    title: str
    authors: List[str]
    year: Optional[int]
    abstract_snippet: str
    citation_count: int
    doi_url: str
    relevance_score: float


class FindReferencesResponse(BaseModel):
    claim: str
    results: List[PaperResult]


# --- Endpoints ---

@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/research", response_model=ResearchResponse)
async def research(request: ResearchRequest):
    _check_keys()
    if not request.topic.strip():
        raise HTTPException(status_code=400, detail="Topic cannot be empty")

    result = await research_agent.ainvoke({
        "topic": request.topic,
        "search_queries": [],
        "search_results": [],
        "report": "",
        "sources": [],
    })

    return ResearchResponse(
        topic=request.topic,
        report=result["report"],
        sources=result["sources"],
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    _check_keys()
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    session_id = request.session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}

    result = await chat_agent.ainvoke(
        {"messages": [HumanMessage(content=request.message)]},
        config=config,
    )

    ai_message = result["messages"][-1]

    return ChatResponse(
        response=ai_message.content,
        session_id=session_id,
    )


# A plain def, not async: find_references makes blocking LLM, HTTP and
# embedding calls, and FastAPI runs sync endpoints in a worker thread so
# they don't stall other requests while it works.
@app.post("/find-references", response_model=FindReferencesResponse)
def find_references_endpoint(request: FindReferencesRequest):
    if not GROQ_API_KEY:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY not configured")
    if not request.claim.strip():
        raise HTTPException(status_code=400, detail="Claim cannot be empty")
    if not 1 <= request.num_results <= 20:
        raise HTTPException(status_code=400, detail="num_results must be between 1 and 20")

    results = find_references(request.claim, request.num_results)

    if not results:
        raise HTTPException(status_code=404, detail="No verified references found for this claim")

    return FindReferencesResponse(claim=request.claim, results=results)
