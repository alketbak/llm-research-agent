import logging
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

logger = logging.getLogger(__name__)

# --- Shared components ---

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# Both clients refuse to be created without a key, which used to stop the app
# from starting at all. With a key missing they get this placeholder instead,
# so the app starts and main.py answers 503 before either client is used.
# Neither client makes a network call when it is created.
_MISSING_KEY_PLACEHOLDER = "missing-api-key"

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=GROQ_API_KEY or _MISSING_KEY_PLACEHOLDER,
)

# include_answer stays off: unlike the old TavilySearchResults, TavilySearch
# passes Tavily's generated answer through to the chat LLM, which would add
# tokens (Groq free tier: 6000 TPM) and an unsourced summary.
tavily_search = TavilySearch(
    tavily_api_key=TAVILY_API_KEY or _MISSING_KEY_PLACEHOLDER,
    max_results=3,
    include_raw_content=False,
    include_answer=False,
)


# --- Research pipeline (structured multi-step) ---

class ResearchState(TypedDict):
    topic: str
    search_queries: list[str]
    search_results: list[dict]
    report: str
    sources: list[dict]


def generate_queries(state: ResearchState) -> dict:
    """Use the LLM to generate targeted search queries from the topic."""
    response = llm.invoke([
        SystemMessage(content=(
            "You are a research assistant. Given a research topic, generate 3 focused "
            "search queries that will help gather comprehensive information. "
            "Return ONLY the queries, one per line, no numbering or bullets."
        )),
        HumanMessage(content=f"Research topic: {state['topic']}"),
    ])
    queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
    return {"search_queries": queries[:3]}


def search_web(state: ResearchState) -> dict:
    """Run Tavily searches for each generated query, deduplicating by URL."""
    all_results = []
    seen_urls = set()

    for query in state["search_queries"]:
        try:
            response = tavily_search.invoke(query)
        except Exception as exc:
            logger.warning("Tavily search failed for query %r: %s", query, exc)
            continue

        # TavilySearch reports problems in its return value instead of raising:
        # a message string when there are no results (handle_tool_error=True),
        # and {"error": exc} on API errors.
        if not isinstance(response, dict):
            logger.warning(
                "Tavily search returned no results for query %r: %s", query, response
            )
            continue
        if "error" in response:
            logger.warning(
                "Tavily search failed for query %r: %s", query, response["error"]
            )
            continue

        for r in response.get("results", []):
            url = r.get("url")
            if url and url not in seen_urls:
                seen_urls.add(url)
                all_results.append(r)

    if not all_results:
        logger.error("No search results for topic %r", state["topic"])

    return {"search_results": all_results}


def synthesize_report(state: ResearchState) -> dict:
    """Synthesize search results into a structured markdown report."""
    if not state["search_results"]:
        return {
            "report": "No sources could be retrieved for this topic. Please try again.",
            "sources": [],
        }

    context = "\n\n".join(
        f"Source: {r.get('url', 'N/A')}\nContent: {r.get('content', '')}"
        for r in state["search_results"]
    )

    response = llm.invoke([
        SystemMessage(content=(
            "You are a research analyst. Synthesize the provided search results "
            "into a well-structured research report with these sections:\n\n"
            "1. **Summary** - A concise overview of findings (2-3 paragraphs)\n"
            "2. **Key Findings** - Bullet points of the most important discoveries\n"
            "3. **Detailed Analysis** - In-depth discussion of the topic\n"
            "4. **Conclusion** - Final thoughts and implications\n\n"
            "Use markdown formatting. Cite sources inline using [Source](URL) format. "
            "Only include information supported by the provided sources."
        )),
        HumanMessage(
            content=f"Research topic: {state['topic']}\n\nSearch Results:\n{context}"
        ),
    ])

    sources = [
        {"title": r.get("url", "").split("/")[-1] or r.get("url", ""), "url": r.get("url", "")}
        for r in state["search_results"]
        if r.get("url")
    ]

    return {"report": response.content, "sources": sources}


def build_research_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("generate_queries", generate_queries)
    graph.add_node("search_web", search_web)
    graph.add_node("synthesize_report", synthesize_report)

    graph.add_edge(START, "generate_queries")
    graph.add_edge("generate_queries", "search_web")
    graph.add_edge("search_web", "synthesize_report")
    graph.add_edge("synthesize_report", END)

    return graph.compile()


# --- Chat agent (conversational with tool use and memory) ---

CHAT_SYSTEM_PROMPT = (
    "You are a helpful research assistant. You can search the web for current "
    "information using the tavily_search tool. When answering questions:\n"
    "- Search for information when you need current or specific data\n"
    "- Cite your sources when providing factual information\n"
    "- Be thorough but concise in your responses\n"
    "- Maintain context from the conversation history"
)

memory = MemorySaver()


def build_chat_graph():
    tools = [tavily_search]
    llm_with_tools = llm.bind_tools(tools)

    def chatbot(state: MessagesState) -> dict:
        messages = [SystemMessage(content=CHAT_SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("chatbot", chatbot)
    graph.add_node("tools", ToolNode(tools))

    graph.add_edge(START, "chatbot")
    graph.add_conditional_edges("chatbot", tools_condition)
    graph.add_edge("tools", "chatbot")

    return graph.compile(checkpointer=memory)


# --- Compiled graphs (import these) ---

research_agent = build_research_graph()
chat_agent = build_chat_graph()
