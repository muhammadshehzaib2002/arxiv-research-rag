"""Tools the retrieval agent can call: the local hybrid index and live paper search over MCP."""
import hashlib

from rag_system import query_rag
from rag_system.query_policy import MCP_SEARCH_TIMEOUT_SECONDS, remaining_seconds, timed_stage
from rag_system.relevance import get_relevance_threshold

LOCAL_RESULTS_PER_QUESTION = 3


def search_local(ctx, question):
    """Ranked local passages that clear the relevance floor; weaker matches are discarded."""
    result = query_rag.retrieve_sources(
        ctx.collection, question, num_results=LOCAL_RESULTS_PER_QUESTION,
        bm25=ctx.bm25, bm25_chunks=ctx.bm25_chunks, **ctx.filters,
    )
    if result.status != "ok":
        return [], result.status
    kept = [s for s in result.sources
            if (s.get("relevance_score") or 0.0) >= get_relevance_threshold(s.get("reranker_provider"))]
    return kept, "ok" if kept else "below_threshold"


def search_live(question, max_results=LOCAL_RESULTS_PER_QUESTION):
    """Live arXiv / Semantic Scholar abstracts; these are unscored and marked as live."""
    from rag_system.mcp_client import get_mcp_client, trigger_background_ingest
    client = get_mcp_client()
    with timed_stage("research_live_search"):
        papers = client.fetch_live_papers(question, max_results=max_results,
                                          timeout=remaining_seconds(MCP_SEARCH_TIMEOUT_SECONDS))
    if not papers:
        return []
    _, sources = client.format_live_context(papers)
    for paper in papers:
        if paper.get("paper_id"):
            try:
                trigger_background_ingest(paper["paper_id"])
            except Exception as exc:
                print(f"⚠️ Research auto-ingest trigger error: {exc}")
    return sources


def source_key(source):
    """Identity for de-duplicating the same passage found by several sub-questions."""
    text = (source.get("text") or "")[:500]
    raw = f"{source.get('paper_id')}|{source.get('page_start')}|{text}"
    return hashlib.sha1(raw.encode("utf-8", "ignore")).hexdigest()


def evidence_block(source):
    """Prompt text for one numbered source, matching the chat pipeline's citation format."""
    if source.get("is_live_mcp"):
        location = f"Live abstract ({source.get('source_type') or 'arXiv'}), published {source.get('published') or 'unknown'}"
    elif source.get("page_start"):
        location = f"Page {source['page_start']}"
    else:
        location = "Page location unavailable (legacy extraction)"
    return (f"Source [{source['index']}]: {source.get('title', 'Unknown Title')} (ID: {source.get('paper_id', '')})\n"
            f"Authors: {source.get('authors', 'Unknown Authors')}\n"
            f"Location: {location}\n"
            f"Text content:\n{source.get('text', '')}\n")
