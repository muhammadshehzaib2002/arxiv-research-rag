"""LangGraph wiring for deep research, plus the single entry point the API and CLI call."""
import threading
import time

from langgraph.graph import END, START, StateGraph

from rag_system.query_policy import RESEARCH_TIMEOUT_SECONDS, allows_live_research, set_deadline
from rag_system.research import agents
from rag_system.research.harness import MAX_CONCURRENCY, RunBudget, Tracer

_graph = None
_graph_lock = threading.Lock()


def build_graph():
    """plan → retrieve (one per sub-question, at the same time) → collect → analyze →
    compare + find_gaps (at the same time) → write → verify. No evidence ends early."""
    graph = StateGraph(agents.ResearchState)
    graph.add_node("plan", agents.plan)
    graph.add_node("retrieve", agents.retrieve)
    graph.add_node("collect", agents.collect)
    graph.add_node("no_evidence", agents.no_evidence)
    graph.add_node("analyze", agents.analyze)
    graph.add_node("compare", agents.compare)
    graph.add_node("find_gaps", agents.find_gaps)
    graph.add_node("write", agents.write)
    graph.add_node("verify", agents.verify)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", agents.dispatch_retrieval, ["retrieve"])
    graph.add_edge("retrieve", "collect")
    graph.add_conditional_edges("collect", agents.route_evidence, ["analyze", "no_evidence"])
    graph.add_edge("analyze", "compare")
    graph.add_edge("analyze", "find_gaps")
    graph.add_edge(["compare", "find_gaps"], "write")
    graph.add_edge("write", "verify")
    graph.add_edge("verify", END)
    graph.add_edge("no_evidence", END)
    return graph.compile()


def get_graph():
    global _graph
    with _graph_lock:
        if _graph is None:
            _graph = build_graph()
        return _graph


def run_research(collection, question, *, chat_history=None, paper_id=None, published_after=None,
                 min_pages=None, enable_mcp_fallback=True, bm25=None, bm25_chunks=None,
                 deadline=None, emit=None, on_token=None):
    """Run the multi-agent pipeline; returns the report, numbered sources, plan, check and trace."""
    deadline = deadline if deadline is not None else time.monotonic() + RESEARCH_TIMEOUT_SECONDS
    set_deadline(deadline)
    tracer = Tracer(emit)
    ctx = agents.ResearchContext(
        collection=collection, deadline=deadline, bm25=bm25, bm25_chunks=bm25_chunks,
        filters={"paper_id": paper_id, "published_after": published_after, "min_pages": min_pages},
        chat_history=chat_history,
        live_allowed=bool(enable_mcp_fallback) and allows_live_research(question, paper_id=paper_id),
        budget=RunBudget(), tracer=tracer, emit=emit, on_token=on_token,
    )
    state = get_graph().invoke(
        {"question": question},
        config={"configurable": {"research": ctx}, "max_concurrency": MAX_CONCURRENCY},
    )
    return {
        "answer": state["report"],
        "sources": state.get("sources", []),
        "plan": state.get("sub_questions", []),
        "verification": state.get("verification"),
        "trace": tracer.records,
        "model_calls": ctx.budget.calls,
    }
