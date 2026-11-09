import os
import sys
import json
import re
import time
import urllib.request
import urllib.parse
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

load_dotenv()


import arxiv
from mcp.server.mcpserver import MCPServer

# Initialize MCP Server
mcp = MCPServer("academic-research-mcp")


# Question and filler words that make arXiv match loosely on everything else in a sentence.
_QUERY_STOPWORDS = frozenset("""
a about above after all also am an and any are as at be been being below between both but by can
could did do does doing during each either explain find for from get give has have how i if in
into is it its list me more most my no nor not of on or our out over please same should show so
some such tell than that the their them then there these they this those through to too under
up us use used uses using very was we were what when where whether which while who whom why will
with would you your compare comparison compared versus vs difference differences different
paper papers research study studies article articles work works recent latest new current
limitation limitations advantage advantages disadvantage disadvantages challenge challenges
overview summary summarize summarise review approach approaches method methods technique techniques
""".split())
_ARXIV_SYNTAX = re.compile(r'\b(?:ti|au|abs|co|jr|cat|rn|id|all):|\b(?:AND|OR|ANDNOT)\b|"')
MAX_QUERY_KEYWORDS = 6


def query_keywords(query: str) -> List[str]:
    """Topic words of a natural-language question, in order, without question or filler words."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+\-]*", query)
    keywords = [w for w in words if w.lower() not in _QUERY_STOPWORDS and (len(w) > 1 or w.isupper())]
    return list(dict.fromkeys(keywords))[:MAX_QUERY_KEYWORDS]


def arxiv_queries(query: str) -> List[str]:
    """arXiv search strings to try in order: all topic words required, then the same words loosely
    (still far tighter than the raw sentence). Queries already in arXiv syntax are sent unchanged."""
    if _ARXIV_SYNTAX.search(query):
        return [query]
    keywords = query_keywords(query)
    if not keywords:
        return [query]
    strict = " AND ".join(f"all:{word}" for word in keywords)
    return [strict] if len(keywords) == 1 else [strict, " ".join(keywords)]


@mcp.tool()
def search_arxiv(query: str, max_results: int = 5) -> str:
    """
    Search live academic research papers from arXiv by query or keywords.
    A plain question is reduced to its topic words, all of which must match; arXiv syntax is used as given.
    Returns metadata including title, authors, publication date, abstract, and PDF link.
    """
    try:
        # One client, so its built-in pause between requests respects arXiv's rate guidance.
        client = arxiv.Client(page_size=max(1, min(int(max_results), 100)))
        papers, seen = [], set()
        for search_query in arxiv_queries(query):
            if len(papers) >= max_results:
                break
            search = arxiv.Search(query=search_query, max_results=max_results,
                                  sort_by=arxiv.SortCriterion.Relevance)
            for res in client.results(search):
                paper_id = res.entry_id.split("/")[-1]
                if paper_id in seen or len(papers) >= max_results:
                    continue
                seen.add(paper_id)
                papers.append({
                    "paper_id": paper_id,
                    "title": res.title.replace("\n", " ").strip(),
                    "authors": [a.name for a in res.authors],
                    "published": res.published.strftime("%Y-%m-%d"),
                    "summary": res.summary.replace("\n", " ").strip(),
                    "pdf_url": res.pdf_url,
                    "categories": res.categories,
                    "source": "arXiv (Live)"
                })

        if not papers:
            return json.dumps({"status": "no_results", "query": query, "papers": []}, indent=2)

        return json.dumps({"status": "success", "count": len(papers), "papers": papers}, indent=2)
    except Exception as e:
        return json.dumps({"status": "error", "message": f"arXiv search failed: {str(e)}"}, indent=2)


@mcp.tool()
def search_semantic_scholar(query: str, limit: int = 5) -> str:
    """
    Search academic papers from Semantic Scholar Academic Graph.
    Includes title, authors, year, citation count, abstract, and open-access links.
    """
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    headers = {
        "User-Agent": "ArxivResearchRAG/1.0 (https://github.com/muhammadshehzaib/arxiv-research-rag)"
    }
    if api_key:
        headers["x-api-key"] = api_key

    encoded_query = urllib.parse.quote(query)
    fields = "paperId,title,authors,abstract,year,citationCount,openAccessPdf,url"
    url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={encoded_query}&limit={limit}&fields={fields}"

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
            raw_papers = data.get("data", [])
            papers = []
            for p in raw_papers:
                authors = [a.get("name", "") for a in p.get("authors", [])]
                pdf_info = p.get("openAccessPdf") or {}
                pdf_url = pdf_info.get("url", "")
                papers.append({
                    "paper_id": p.get("paperId", ""),
                    "title": p.get("title", ""),
                    "authors": authors,
                    "published": str(p.get("year", "Unknown")),
                    "citation_count": p.get("citationCount", 0),
                    "summary": p.get("abstract") or "No abstract available.",
                    "pdf_url": pdf_url,
                    "url": p.get("url", ""),
                    "source": "Semantic Scholar (Live)"
                })
            return json.dumps({"status": "success", "count": len(papers), "papers": papers}, indent=2)
    except urllib.error.HTTPError as e:
        if e.code == 429:
            return json.dumps({
                "status": "rate_limited",
                "message": "Semantic Scholar public rate limit reached. Consider adding SEMANTIC_SCHOLAR_API_KEY to .env or using search_arxiv.",
                "papers": []
            }, indent=2)
        return json.dumps({"status": "error", "message": f"Semantic Scholar HTTP {e.code}: {e.reason}"}, indent=2)
    except Exception as e:
        return json.dumps({"status": "error", "message": f"Semantic Scholar search failed: {str(e)}"}, indent=2)


@mcp.tool()
def fetch_paper_by_id(paper_id: str) -> str:
    """
    Fetch exact metadata and abstract for an arXiv paper given its ID (e.g. '2305.14314').
    """
    try:
        client = arxiv.Client()
        search = arxiv.Search(id_list=[paper_id.strip()])
        results = list(client.results(search))
        if not results:
            return json.dumps({"status": "not_found", "paper_id": paper_id}, indent=2)
        res = results[0]
        paper = {
            "paper_id": res.entry_id.split("/")[-1],
            "title": res.title.replace("\n", " ").strip(),
            "authors": [a.name for a in res.authors],
            "published": res.published.strftime("%Y-%m-%d"),
            "summary": res.summary.replace("\n", " ").strip(),
            "pdf_url": res.pdf_url,
            "categories": res.categories,
            "source": "arXiv (Direct ID Lookup)"
        }
        return json.dumps({"status": "success", "paper": paper}, indent=2)
    except Exception as e:
        return json.dumps({"status": "error", "message": f"Paper lookup failed: {str(e)}"}, indent=2)


@mcp.tool()
def search_local_rag(query: str, num_results: int = 3) -> str:
    """
    Query the local hybrid RAG (Chroma DB embeddings + SQLite FTS5 BM25) over indexed research papers.
    """
    try:
        from rag_system.query_rag import init_services, query_rag
        collection = init_services()
        answer, sources = query_rag(collection, query, num_results=num_results)
        return json.dumps({
            "status": "success",
            "answer": answer,
            "sources": sources
        }, indent=2)
    except Exception as e:
        return json.dumps({"status": "error", "message": f"Local RAG search failed: {str(e)}"}, indent=2)


@mcp.tool()
def ingest_live_paper_to_rag(paper_id: str) -> str:
    """
    Download a live arXiv paper PDF, extract & chunk its text, compute embeddings,
    and index it into local Chroma DB vector store and SQLite FTS5 BM25 index.
    """
    try:
        from rag_system.utils import date_to_int
        import sqlite3

        paper_id = paper_id.strip()
        if not re.fullmatch(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?", paper_id):
            raise ValueError("Invalid arXiv paper ID.")
        client = arxiv.Client()
        search = arxiv.Search(id_list=[paper_id])
        results = list(client.results(search))
        if not results:
            return json.dumps({"status": "not_found", "message": f"Paper {paper_id} not found on arXiv."}, indent=2)
        
        result = results[0]
        pdf_dir = os.path.join("data", "papers")
        os.makedirs(pdf_dir, exist_ok=True)
        
        safe_title = "".join(c if c.isalnum() or c in (' ', '_', '-') else '' for c in result.title).strip()
        filename = f"{paper_id.replace(chr(47), chr(95))}_{safe_title[:40]}.pdf"
        filepath = os.path.join(pdf_dir, filename)
        
        if not os.path.exists(filepath):
            from urllib.request import urlretrieve
            urlretrieve(result.pdf_url, filepath)
            
        from rag_system.pdf_extraction import extract_pdf
        pages = extract_pdf(filepath)
        total_pages = len(pages)
        if not any(page["text"].strip() for page in pages):
            raise RuntimeError("PDF has no readable text; enable OCR or visual extraction.")

        from rag_system.ingestion import build_paper_chunks, index_paper
        from rag_system.query_rag import init_services
        paper = {
            "paper_id": paper_id, "title": result.title,
            "authors": [author.name for author in result.authors],
            "published": result.published.strftime("%Y-%m-%d"),
            "summary": result.summary, "pdf_url": result.pdf_url, "categories": result.categories,
        }
        chunks, parents = build_paper_chunks(pages, paper, total_pages)
        index_paper(init_services(), paper, chunks, parents, pages=pages)

        return json.dumps({
            "status": "success",
            "message": f"Successfully downloaded, chunked, and embedded '{result.title}' into Chroma DB ({len(chunks)} chunks).",
            "paper_id": paper_id,
            "chunks_count": len(chunks)
        }, indent=2)

    except Exception as e:
        return json.dumps({"status": "error", "message": f"Ingestion failed: {str(e)}"}, indent=2)


if __name__ == "__main__":
    # Runs the MCP server with stdio transport by default
    mcp.run()
