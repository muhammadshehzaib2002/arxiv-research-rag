"""Bounded Gemini generation with explicit model fallback and usage accounting.

When every Gemini model fails with a transient error (rate limit, quota, outage), text prompts
fall back to Groq's OpenAI-compatible API, rotating across the configured Groq keys.
"""
import itertools
import json
import os
import time
from types import SimpleNamespace
import google.generativeai as genai
import requests

from rag_system.observability import event, record_generation
from rag_system.query_policy import QueryDeadlineExceeded, remaining_seconds, GEMINI_TIMEOUT_SECONDS

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_groq_turn = itertools.count()
# gpt-oss writes citations as 【Source 1】 with non-breaking hyphens and narrow spaces; the
# frontend links and the citation checker only recognise plain "[Source 1]".
_GROQ_TEXT_FIXES = str.maketrans({"【": "[", "】": "]", "‐": "-", "‑": "-",
                                  " ": " ", " ": " "})


class StreamInterruptedError(RuntimeError):
    """A partial answer must not be retried, cached, or treated as complete."""


class GroqHTTPError(RuntimeError):
    def __init__(self, status, detail):
        super().__init__(f"Groq HTTP {status}: {detail}")
        self.status = status


def retryable(exc):
    return isinstance(exc, TimeoutError) or any(word in (type(exc).__name__ + " " + str(exc)).lower()
        for word in ("429", "503", "quota", "resourceexhausted", "unavailable", "deadlineexceeded", "timeout"))


def groq_keys():
    """GROQ_API_KEY plus GROQ_API_KEY1..GROQ_API_KEY9, without blanks or duplicates."""
    names = ["GROQ_API_KEY"] + [f"GROQ_API_KEY{i}" for i in range(1, 10)]
    return list(dict.fromkeys(value for value in (os.getenv(name, "").strip() for name in names) if value))


def _groq_usage(usage):
    usage = usage or {}
    return SimpleNamespace(prompt_token_count=usage.get("prompt_tokens"),
                           candidates_token_count=usage.get("completion_tokens"),
                           total_token_count=usage.get("total_tokens"))


def _groq_request(key, body, on_token, timeout):
    """One Groq call; returns (text, usage dict). Streams through `on_token` when given."""
    stream = on_token is not None
    with requests.post(GROQ_URL, json=body, timeout=timeout, stream=stream,
                       headers={"Authorization": f"Bearer {key}"}) as response:
        if response.status_code != 200:
            raise GroqHTTPError(response.status_code, response.text[:300])
        if not stream:
            data = response.json()
            return (data["choices"][0]["message"].get("content") or "").translate(_GROQ_TEXT_FIXES), data.get("usage")
        # The event stream names no charset, so requests would decode its UTF-8 as Latin-1.
        response.encoding = "utf-8"
        parts, usage = [], None
        for line in response.iter_lines(decode_unicode=True):
            remaining_seconds()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage
            for choice in chunk.get("choices", [])[:1]:
                piece = ((choice.get("delta") or {}).get("content") or "").translate(_GROQ_TEXT_FIXES)
                if piece:
                    parts.append(piece)
                    on_token(piece)
        return "".join(parts), usage


def groq_models():
    """GROQ_MODEL, then GROQ_FALLBACK_MODELS; each Groq model has its own per-minute token limit."""
    primary = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    extra = os.getenv("GROQ_FALLBACK_MODELS", "openai/gpt-oss-20b").split(",")
    return list(dict.fromkeys([primary] + [name.strip() for name in extra if name.strip()]))


def groq_generate(prompt, keys, on_token=None, json_mode=False, timeout_cap=GEMINI_TIMEOUT_SECONDS,
                  fallback=True):
    """Ask Groq, rotating keys; when every key is limited on one model, try the next Groq model."""
    start = next(_groq_turn) % len(keys)
    last_error = None
    for model in groq_models():
        result, last_error = _groq_model_generate(model, prompt, keys[start:] + keys[:start], on_token,
                                                  json_mode, timeout_cap, fallback)
        if result is not None:
            return result
    raise last_error


def _groq_model_generate(model, prompt, keys, on_token, json_mode, timeout_cap, fallback):
    """Returns (result, None), or (None, error) when every key was limited or rejected."""
    name = f"groq/{model}"
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if on_token is not None:
        body["stream"] = True
    last_error = None
    for key in keys:
        emitted = []
        def track(piece):
            emitted.append(piece)
            on_token(piece)
        try:
            text, usage = _groq_request(key, body, track if on_token is not None else None,
                                        remaining_seconds(timeout_cap))
            if not text.strip():
                raise ValueError("The model returned no answer text.")
            result = SimpleNamespace(text=text, usage_metadata=_groq_usage(usage))
            record_generation(name, response=result)
            if fallback:
                event("generation_fallback_succeeded", model=name)
            return result, None
        except QueryDeadlineExceeded:
            raise
        except Exception as exc:
            record_generation(name, error=exc)
            if isinstance(exc, GroqHTTPError):
                event("groq_rejected", model=name, status=exc.status, detail=str(exc)[:240])
            last_error = exc
            if emitted:
                raise StreamInterruptedError("The answer stream was interrupted. Please try again.") from exc
            key_problem = isinstance(exc, GroqHTTPError) and exc.status in (401, 403)
            if not (key_problem or retryable(exc) or isinstance(exc, requests.RequestException)):
                raise
    return None, last_error


def _wants_json(kwargs):
    config = kwargs.get("generation_config")
    mime = config.get("response_mime_type") if isinstance(config, dict) else getattr(config, "response_mime_type", None)
    return mime == "application/json"


def generate_content(prompt, model_name=None, on_token=None, **kwargs):
    primary = model_name or os.getenv("LLM_MODEL", "gemini-2.5-flash")
    models = list(dict.fromkeys([primary] + [name.strip() for name in
        os.getenv("LLM_FALLBACK_MODELS", "").split(",") if name.strip()]))
    last_error = None
    provided_options = kwargs.pop("request_options", {})
    primary_model = kwargs.pop("primary_model", None)
    # Long research reports may raise the per-call cap; the request deadline still applies.
    timeout_cap = float(kwargs.pop("timeout_cap", GEMINI_TIMEOUT_SECONDS))
    # Groq takes text only; image prompts (PDF visual transcription) stay on Gemini.
    keys = groq_keys() if isinstance(prompt, str) else []
    json_mode = _wants_json(kwargs)
    # LLM_PROVIDER=groq asks Groq first and keeps Gemini as the backup; a caller-supplied
    # model object (the evaluation judge) always stays on Gemini.
    groq_first = (bool(keys) and primary_model is None
                  and os.getenv("LLM_PROVIDER", "gemini").strip().lower() == "groq")
    if groq_first:
        try:
            return groq_generate(prompt, keys, on_token=on_token, json_mode=json_mode,
                                 timeout_cap=timeout_cap, fallback=False)
        except (QueryDeadlineExceeded, StreamInterruptedError):
            raise
        except Exception as exc:
            last_error = exc
            event("generation_fallback", from_model="groq", to_model=models[0])
    for index, name in enumerate(models):
        for attempt in range(2):
            emitted = False
            response = None
            options = dict(provided_options)
            options["timeout"] = min(float(options.get("timeout", timeout_cap)),
                                     remaining_seconds(timeout_cap))
            try:
                model = primary_model if index == 0 and primary_model is not None else genai.GenerativeModel(model_name=name)
                response = model.generate_content(
                    prompt, request_options=options, **({"stream": True} if on_token is not None else {}), **kwargs)
                if on_token is not None:
                    answer_parts = []
                    for chunk in response:
                        remaining_seconds()
                        # Usage-only and safety chunks may contain no text parts.
                        text = "".join(part.text for candidate in chunk.candidates[:1]
                                       for part in candidate.content.parts if part.text and not getattr(part, "thought", False))
                        if text:
                            emitted = True
                            answer_parts.append(text)
                            on_token(text)
                    remaining_seconds()
                    if not answer_parts:
                        raise ValueError("The model returned no answer text.")
                record_generation(name, response=response)
                if index or groq_first:
                    event("generation_fallback_succeeded", model=name)
                return (SimpleNamespace(text="".join(answer_parts), usage_metadata=response.usage_metadata)
                        if on_token is not None else response)
            except Exception as exc:
                record_generation(name, response=response if emitted else None, error=exc)
                last_error = exc
                if emitted:
                    # Restarting after visible text would join two different answers.
                    raise StreamInterruptedError("The answer stream was interrupted. Please try again.") from exc
                if not retryable(exc):
                    raise
                if attempt == 0:
                    time.sleep(min(0.25, remaining_seconds(0.25)))
        if index + 1 < len(models):
            event("generation_fallback", from_model=name, to_model=models[index + 1])
    if keys and not groq_first:
        event("generation_fallback", from_model=models[-1], to_model="groq")
        return groq_generate(prompt, keys, on_token=on_token, json_mode=json_mode, timeout_cap=timeout_cap)
    raise last_error
