import os
import json
import asyncio
import time
from functools import partial
from contextlib import aclosing
from contextvars import copy_context
from threading import Event
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal
from rag_system.security import guard_api
from rag_system.account_routes import router as account_router
from rag_system import accounts
from rag_system.observability import ObservabilityMiddleware, event, metrics_snapshot, record_failure
from rag_system.generation import StreamInterruptedError
from rag_system.privacy import privacy_summary, redact

# Import RAG pipeline from query_rag
from rag_system.query_rag import init_services, query_rag, warm_query_models
from rag_system.utils import to_jsonable
from rag_system.query_policy import QUERY_TIMEOUT_SECONDS, RESEARCH_TIMEOUT_SECONDS, quick_reply
from rag_system.research.graph import run_research
from rag_system.research.harness import bounded_int
app = FastAPI(title="arXiv Research RAG Web UI")

# Same-origin UI needs no CORS. Additional browser origins must be explicit.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("RAG_ALLOWED_ORIGINS", "").split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)
app.middleware("http")(guard_api)
app.include_router(account_router)
app.add_middleware(ObservabilityMiddleware)

# Global database collection and BM25 search reference
collection = None
bm25 = None
bm25_chunks = None
query_slots = asyncio.Semaphore(4)
# A research run makes several model calls for up to RESEARCH_TIMEOUT_SECONDS; keep few at once.
research_slots = asyncio.Semaphore(bounded_int("RESEARCH_MAX_CONCURRENT_RUNS", 2, 1, 8))


@app.get("/api/health")
def get_health():
    """Cheap service check; readiness indicates whether RAG initialized at startup."""
    return {"status": "ok", "rag_ready": collection is not None}


@app.get("/api/metrics")
def get_metrics():
    return metrics_snapshot()


@app.get("/api/privacy")
def get_privacy():
    """Where questions go and how long data is kept, for the privacy notice."""
    return privacy_summary()

@app.on_event("startup")
def startup_event():
    global collection, bm25, bm25_chunks
    try:
        collection = init_services()
    except Exception as e:
        print(f"❌ Failed to initialize RAG services on startup: {e}")

    if collection is not None and os.getenv("RAG_WARM_QUERY_MODELS", "1") == "1":
        try:
            warm_query_models()
        except Exception as e:
            print(f"⚠️ Query model warm-up failed: {e}", flush=True)
        
    fts_db_path = os.path.join("data", "bm25_fts.db")
    if os.path.exists(fts_db_path):
        print("⚡ Using disk-backed SQLite FTS5 inverted index for BM25 search (0 MB RAM overhead).")
    else:
        try:
            from rag_system.query_rag import init_bm25
            bm25, bm25_chunks = init_bm25()
            print("✅ BM25 sparse search index initialized on startup.")
        except Exception as e:
            print(f"❌ Failed to initialize BM25 sparse search index: {e}")

RETENTION_INTERVAL_SECONDS = 6 * 3600


async def _retention_loop():
    """Apply the data retention policy now and every few hours while the server runs."""
    while True:
        try:
            removed = await asyncio.to_thread(accounts.purge_expired)
            if any(removed.values()):
                event("retention_purge", retention_days=accounts.retention_days(), **removed)
        except Exception as exc:
            record_failure("retention_purge", type(exc).__name__)
        await asyncio.sleep(RETENTION_INTERVAL_SECONDS)


@app.on_event("startup")
async def start_retention():
    app.state.retention_task = asyncio.create_task(_retention_loop())


@app.on_event("shutdown")
async def stop_retention():
    task = getattr(app.state, "retention_task", None)
    if task is not None:
        task.cancel()


class ChatMessage(BaseModel):
    role: Literal["user", "human", "assistant", "ai", "model"]
    content: str = Field(max_length=4000)

    @field_validator("content")
    @classmethod
    def private_content(cls, value):
        # Earlier turns go to the LLM providers too, so they are masked like the question.
        return redact(value)


class ResearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    paper_id: Optional[str] = Field(default=None, max_length=80)
    published_after: Optional[str] = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    min_pages: Optional[int] = Field(default=None, ge=1, le=10000)
    chat_history: Optional[list[ChatMessage]] = Field(default=None, max_length=12)
    enable_mcp_fallback: Optional[bool] = True

    @field_validator("query")
    @classmethod
    def nonblank_query(cls, value):
        if not value.strip():
            raise ValueError("Question cannot be blank.")
        # Masked before it reaches the LLM providers, live paper search, the cache and the logs.
        return redact(value)

    def history_dicts(self):
        return [message.model_dump() for message in self.chat_history] if self.chat_history else None


class QueryRequest(ResearchRequest):
    num_results: int = Field(default=3, ge=1, le=10)

@app.get("/api/papers")
def get_papers():
    metadata_path = os.path.join("data", "papers_metadata.json")
    if not os.path.exists(metadata_path):
        return []
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail="The request failed. Check server logs.")

@app.get("/api/stats")
def get_stats():
    global collection
    if collection is None:
        try:
            collection = init_services()
        except Exception:
            pass
            
    metadata_path = os.path.join("data", "papers_metadata.json")
    paper_count = 0
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                paper_count = len(json.load(f))
        except Exception:
            pass
            
    chunk_count = 0
    if collection is not None:
        try:
            chunk_count = collection.count()
        except Exception:
            pass
            
    return to_jsonable({"papers": paper_count, "chunks": chunk_count})

@app.post("/api/query")
async def post_query(req: QueryRequest):
    global collection, bm25, bm25_chunks
    # Short conversational requests do not need an initialized database.
    reply = quick_reply(req.query)
    if reply is not None:
        return {"answer": reply, "sources": []}
    request_started = time.monotonic()
    deadline = request_started + QUERY_TIMEOUT_SECONDS
    if collection is None:
        try:
            collection = await asyncio.wait_for(asyncio.to_thread(init_services), timeout=max(0.1, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="RAG initialization took too long. Please try again.")
        except Exception as e:
            raise HTTPException(status_code=500, detail="Research services are unavailable.")

    if query_slots.locked():
        raise HTTPException(status_code=503, detail="Research service is busy. Please try again shortly.")
    await query_slots.acquire()
    try:
        work = partial(query_rag,
            collection,
            req.query,
            num_results=req.num_results,
            paper_id=req.paper_id,
            published_after=req.published_after,
            min_pages=req.min_pages,
            bm25=bm25,
            bm25_chunks=bm25_chunks,
            chat_history=req.history_dicts(),
            enable_mcp_fallback=req.enable_mcp_fallback if req.enable_mcp_fallback is not None else True,
            deadline=deadline,
        )
        future = asyncio.get_running_loop().run_in_executor(None, copy_context().run, work)
        future.add_done_callback(lambda completed: query_slots.release())
        answer, sources = await asyncio.wait_for(
            asyncio.shield(future), timeout=max(0.1, deadline - time.monotonic())
        )
        # A delayed event loop may observe completion and the timeout together.
        # Enforce the actual deadline even when wait_for returns a result.
        if time.monotonic() >= deadline:
            raise HTTPException(status_code=504, detail="Research query took too long. Please try a more specific question.")
        return to_jsonable({"answer": redact(answer), "sources": sources})
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Research query took too long. Please try a more specific question.")
    except Exception as e:
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(status_code=500, detail="The request failed. Check server logs.")
    finally:
        print(f"[RAG timing] request_total: {(time.monotonic() - request_started) * 1000:.0f} ms", flush=True)


def _ndjson(payload):
    return json.dumps(to_jsonable(payload), ensure_ascii=False) + "\n"


async def _ensure_collection(deadline):
    """Open the research library on first use; returns a client-facing error message or None."""
    global collection
    if collection is not None:
        return None
    try:
        collection = await asyncio.wait_for(
            asyncio.to_thread(init_services), timeout=max(0.1, deadline - time.monotonic())
        )
    except asyncio.TimeoutError:
        return "The research library took too long to start. Please try again."
    except Exception:
        return "The research library is unavailable. Please try again shortly."
    return None


async def _relay(slots, deadline, run, failure_message, too_long_message):
    """Run blocking `run(publish)` in a worker and yield its events as NDJSON lines.
    `run` returns the final result fields; a closed client stops the worker at its next publish."""
    if slots.locked():
        yield _ndjson({"type": "error", "message": "The research service is busy. Please try again shortly."})
        return

    await slots.acquire()
    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    stopped = Event()

    def publish(payload):
        if stopped.is_set():
            raise StreamInterruptedError("The client stopped reading the answer.")
        def enqueue():
            if not stopped.is_set():
                queue.put_nowait(payload)
        loop.call_soon_threadsafe(enqueue)

    def finished(future):
        slots.release()
        try:
            result = future.result()
            # Output filter: the browser replaces the streamed text with this final answer.
            if isinstance(result.get("answer"), str):
                result = {**result, "answer": redact(result["answer"])}
            if not stopped.is_set():
                queue.put_nowait({"type": "result", **result})
        except Exception:
            if not stopped.is_set():
                queue.put_nowait({"type": "error", "message": failure_message})

    future = loop.run_in_executor(None, copy_context().run, partial(run, publish))
    future.add_done_callback(finished)

    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=max(0.1, deadline - time.monotonic()))
            except asyncio.TimeoutError:
                yield _ndjson({"type": "error", "message": too_long_message})
                return
            if time.monotonic() >= deadline:
                yield _ndjson({"type": "error", "message": too_long_message})
                return
            yield _ndjson(event)
            if event["type"] in ("result", "error"):
                return
    finally:
        stopped.set()


def _ndjson_response(events):
    return StreamingResponse(
        events, media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/query/stream")
async def stream_query(req: QueryRequest):
    """Stream query stages, source metadata, answer deltas, and the final result."""
    async def events():
        reply = quick_reply(req.query)
        if reply is not None:
            yield _ndjson({"type": "result", "answer": reply, "sources": []})
            return

        deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS
        yield _ndjson({"type": "status", "stage": "local_search"})
        problem = await _ensure_collection(deadline)
        if problem:
            yield _ndjson({"type": "error", "message": problem})
            return

        def run(publish):
            answer, sources = query_rag(
                collection, req.query,
                num_results=req.num_results,
                paper_id=req.paper_id,
                published_after=req.published_after,
                min_pages=req.min_pages,
                bm25=bm25,
                bm25_chunks=bm25_chunks,
                chat_history=req.history_dicts(),
                enable_mcp_fallback=req.enable_mcp_fallback if req.enable_mcp_fallback is not None else True,
                deadline=deadline,
                progress=lambda stage: publish({"type": "status", "stage": stage}),
                on_token=lambda text: publish({"type": "delta", "text": text}),
                on_sources=lambda sources: publish({"type": "sources", "sources": sources}),
            )
            return {"answer": answer, "sources": sources}

        async with aclosing(_relay(
            query_slots, deadline, run,
            "We couldn't finish that search. Please try again.",
            "This search is taking too long. Please try a more specific question.",
        )) as stream:
            async for line in stream:
                yield line

    return _ndjson_response(events())


@app.post("/api/research/stream")
async def stream_research(req: ResearchRequest):
    """Stream a multi-agent research run: plan, agent steps, sources, report deltas, final result."""
    async def events():
        reply = quick_reply(req.query)
        if reply is not None:
            yield _ndjson({"type": "result", "answer": reply, "sources": []})
            return

        deadline = time.monotonic() + RESEARCH_TIMEOUT_SECONDS
        yield _ndjson({"type": "status", "stage": "planning"})
        problem = await _ensure_collection(deadline)
        if problem:
            yield _ndjson({"type": "error", "message": problem})
            return

        def run(publish):
            return run_research(
                collection, req.query,
                chat_history=req.history_dicts(),
                paper_id=req.paper_id,
                published_after=req.published_after,
                min_pages=req.min_pages,
                enable_mcp_fallback=req.enable_mcp_fallback if req.enable_mcp_fallback is not None else True,
                bm25=bm25,
                bm25_chunks=bm25_chunks,
                deadline=deadline,
                emit=publish,
                on_token=lambda text: publish({"type": "delta", "text": text}),
            )

        async with aclosing(_relay(
            research_slots, deadline, run,
            "We couldn't finish this research report. Please try again.",
            "This research report is taking too long. Please try a narrower question.",
        )) as stream:
            async for line in stream:
                yield line

    return _ndjson_response(events())

@app.get("/api/eval/latest")
def get_eval_latest():
    results_path = os.path.join("data", "eval_results.json")
    if not os.path.exists(results_path):
        return {"status": "no_runs_yet", "message": "No evaluation has been run yet."}
    try:
        with open(results_path, "r", encoding="utf-8") as f:
            return to_jsonable(verified_evaluation(json.load(f)))
    except Exception as e:
        raise HTTPException(status_code=500, detail="The request failed. Check server logs.")

@app.get("/api/eval/history")
def get_eval_history():
    history_path = os.path.join("data", "eval_history.json")
    if not os.path.exists(history_path):
        return []
    try:
        with open(history_path, "r", encoding="utf-8") as f:
            return to_jsonable([verified_evaluation(run) for run in json.load(f)])
    except Exception as e:
        raise HTTPException(status_code=500, detail="The request failed. Check server logs.")

def verified_evaluation(run):
    """Old placeholder-based evaluations are not valid baselines."""
    if run.get("schema_version") == 2:
        return run
    result = dict(run, status="legacy_unverified")
    for key in ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "average_score"):
        result[key] = None
    result["details"] = [dict(case, faithfulness=None, answer_relevancy=None,
                             context_precision=None, context_recall=None) for case in run.get("details", [])]
    return result


@app.post("/api/eval/run")
def post_eval_run():
    try:
        from scripts.evaluate_rag import run_evaluation
        results = run_evaluation()
        if results is None:
            raise HTTPException(status_code=500, detail="Evaluation failed to run. Check server logs.")
        return to_jsonable(results)
    except Exception as e:
        raise HTTPException(status_code=500, detail="The request failed. Check server logs.")

@app.get("/api/graph/stats")
def get_graph_stats():
    from rag_system.knowledge_graph import get_knowledge_graph
    kg = get_knowledge_graph()
    return kg.stats()

@app.get("/api/graph/paper/{paper_id}")
def get_graph_paper(paper_id: str):
    from rag_system.knowledge_graph import get_knowledge_graph
    kg = get_knowledge_graph()
    network = kg.get_paper_network(paper_id)
    if not network:
        raise HTTPException(status_code=404, detail=f"Paper {paper_id} not found in Knowledge Graph")
    return network

@app.get("/api/graph/author/{author_name}")
def get_graph_author(author_name: str):
    from rag_system.knowledge_graph import get_knowledge_graph
    kg = get_knowledge_graph()
    network = kg.get_author_network(author_name)
    if not network:
        raise HTTPException(status_code=404, detail=f"Author {author_name} not found in Knowledge Graph")
    return network

# Setup static folders
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
os.makedirs(static_dir, exist_ok=True)

# HEAD is accepted too: some link-preview fetchers check the page with HEAD first.
@app.api_route("/", methods=["GET", "HEAD"])
def read_root():
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "Welcome to arXiv RAG Web UI. static/index.html is missing."}

# Mount static folder for assets (js, css) under /static
app.mount("/static", StaticFiles(directory=static_dir), name="static")

if __name__ == "__main__":
    import uvicorn
    # Enable environment encoding globally for Windows consoles
    os.environ["PYTHONIOENCODING"] = "utf-8"
    uvicorn.run("rag_system.app:app", host="127.0.0.1", port=8000, reload=True)
