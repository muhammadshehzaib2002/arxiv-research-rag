"""Harness around the research agents: call budget, validated outputs, context limits, tracing."""
import json
import os
import re
import threading
import time
from contextlib import contextmanager

from pydantic import ValidationError

from rag_system.generation import generate_content
from rag_system.observability import event
from rag_system.query_policy import remaining_seconds, timed_stage


def bounded_int(name, default, low, high):
    """Read an integer setting; out-of-range values are clamped, unreadable ones use the default."""
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return min(max(value, low), high)


MAX_SUB_QUESTIONS = bounded_int("RESEARCH_MAX_SUBQUESTIONS", 3, 1, 5)
MAX_SOURCES = bounded_int("RESEARCH_MAX_SOURCES", 8, 2, 12)
MAX_LLM_CALLS = bounded_int("RESEARCH_MAX_LLM_CALLS", 12, 6, 30)
MAX_CONTEXT_CHARS = bounded_int("RESEARCH_MAX_CONTEXT_CHARS", 24000, 4000, 200000)
MAX_CONCURRENCY = bounded_int("RESEARCH_MAX_CONCURRENCY", 3, 1, 8)
AGENT_TIMEOUT_SECONDS = bounded_int("RESEARCH_AGENT_TIMEOUT_SECONDS", 45, 5, 300)


class AgentOutputError(RuntimeError):
    """An agent kept returning output that did not match its schema."""


class BudgetExceeded(RuntimeError):
    """The run has used its allowed number of model calls."""


class RunBudget:
    """Counts model calls across parallel agents; `reserve` keeps calls back for later agents."""

    def __init__(self, max_calls=None):
        self.max_calls = max_calls or MAX_LLM_CALLS
        self.calls = 0
        self._lock = threading.Lock()

    def spend(self, agent, reserve=0):
        with self._lock:
            if self.calls + reserve >= self.max_calls:
                event("research_budget_exceeded", agent=agent, calls=self.calls, max_calls=self.max_calls)
                raise BudgetExceeded(f"Research run reached its limit of {self.max_calls} model calls.")
            self.calls += 1


class Tracer:
    """Per-run record of each agent step; also streamed to the client as `agent` events."""

    def __init__(self, emit=None):
        self.emit = emit
        self.records = []
        self._lock = threading.Lock()

    @contextmanager
    def step(self, agent, **detail):
        record = {"agent": agent, "status": "running", **detail}
        started = time.monotonic()
        self._publish(dict(record))
        try:
            yield record
            if record["status"] == "running":
                record["status"] = "done"
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = type(exc).__name__
            raise
        finally:
            record["duration_ms"] = round((time.monotonic() - started) * 1000)
            with self._lock:
                self.records.append(record)
            event("research_agent", **record)
            if record["status"] == "failed":
                # Never let a closed client stream hide the agent's own error.
                try:
                    self._publish(dict(record))
                except Exception:
                    pass
            else:
                self._publish(dict(record))

    def _publish(self, record):
        if self.emit:
            self.emit({"type": "agent", **record})


def _strip_fences(text):
    match = re.match(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", text or "", re.S)
    return match.group(1) if match else (text or "")


def _short_errors(exc, limit=5):
    return "\n".join(f"- {'.'.join(str(p) for p in err['loc']) or 'root'}: {err['msg']}"
                     for err in exc.errors()[:limit])


def structured_call(agent, prompt, schema, budget, reserve=0):
    """Ask for JSON matching `schema`; one repair attempt quotes the validation errors back."""
    instructions = (f"{prompt}\n\nRespond with JSON only, matching this JSON Schema:\n"
                    f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}")
    request, last_error = instructions, None
    for attempt in range(2):
        budget.spend(agent, reserve=reserve)
        with timed_stage(f"research_{agent}"):
            response = generate_content(
                request, timeout_cap=AGENT_TIMEOUT_SECONDS,
                generation_config={"response_mime_type": "application/json"},
                request_options={"timeout": remaining_seconds(AGENT_TIMEOUT_SECONDS)},
            )
        try:
            return schema.model_validate_json(_strip_fences(response.text))
        except ValidationError as exc:
            last_error = exc
            event("research_invalid_output", agent=agent, attempt=attempt + 1, errors=exc.error_count())
            request = (f"{instructions}\n\nYour previous reply did not match the schema:\n"
                       f"{_short_errors(exc)}\nReturn only the corrected JSON.")
    raise AgentOutputError(f"The {agent} agent returned invalid output twice.") from last_error


def text_call(agent, prompt, budget, on_token=None):
    """Free-text generation (the report); streams through `on_token` when given."""
    budget.spend(agent)
    with timed_stage(f"research_{agent}"):
        response = generate_content(
            prompt, timeout_cap=AGENT_TIMEOUT_SECONDS,
            request_options={"timeout": remaining_seconds(AGENT_TIMEOUT_SECONDS)},
            **({"on_token": on_token} if on_token is not None else {}),
        )
    return response.text


def fit_blocks(blocks, max_chars=None):
    """Give every evidence block an equal share of the character budget so none is dropped."""
    max_chars = max_chars or MAX_CONTEXT_CHARS
    if not blocks:
        return ""
    share = max(400, max_chars // len(blocks))
    return "\n---\n".join(block if len(block) <= share else block[:share].rstrip() + " [...truncated]"
                          for block in blocks)


def valid_ids(ids, source_count):
    """Keep only citations that point at a real source, in first-seen order."""
    return [i for i in dict.fromkeys(ids) if isinstance(i, int) and 1 <= i <= source_count]


CITATION = re.compile(r"\[((?:Sources?\s+\d+|\d+)(?:\s*,\s*(?:Sources?\s+\d+|\d+))*)\]", re.I)


def cited_ids(text):
    """Source numbers cited as [Source 1], [Source 1, Source 2] or [1, 2]."""
    found = []
    for group in CITATION.findall(text or ""):
        found.extend(int(n) for n in re.findall(r"\d+", group))
    return list(dict.fromkeys(found))
