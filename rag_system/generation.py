"""Bounded Gemini generation with explicit model fallback and usage accounting."""
import os
import time
from types import SimpleNamespace
import google.generativeai as genai

from rag_system.observability import event, record_generation
from rag_system.query_policy import remaining_seconds, GEMINI_TIMEOUT_SECONDS


class StreamInterruptedError(RuntimeError):
    """A partial answer must not be retried, cached, or treated as complete."""


def retryable(exc):
    return isinstance(exc, TimeoutError) or any(word in (type(exc).__name__ + " " + str(exc)).lower()
        for word in ("429", "503", "quota", "resourceexhausted", "unavailable", "deadlineexceeded", "timeout"))


def generate_content(prompt, model_name=None, on_token=None, **kwargs):
    primary = model_name or os.getenv("LLM_MODEL", "gemini-2.5-flash")
    models = list(dict.fromkeys([primary] + [name.strip() for name in
        os.getenv("LLM_FALLBACK_MODELS", "").split(",") if name.strip()]))
    last_error = None
    provided_options = kwargs.pop("request_options", {})
    primary_model = kwargs.pop("primary_model", None)
    # Long research reports may raise the per-call cap; the request deadline still applies.
    timeout_cap = float(kwargs.pop("timeout_cap", GEMINI_TIMEOUT_SECONDS))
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
                if index:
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
    raise last_error
