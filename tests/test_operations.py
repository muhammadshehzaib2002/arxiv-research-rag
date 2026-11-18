import json
import os
import time
import unittest
from collections import Counter, deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from rag_system import app, generation, observability as obs
from rag_system.query_policy import set_deadline


class OperationsTests(unittest.TestCase):
    def setUp(self):
        for name, value in (("_counts", Counter()), ("_models", {}), ("_failures", deque()), ("_latencies", deque())):
            self.enterContext(patch.object(obs, name, value))
        self.enterContext(patch.dict(os.environ, {"LLM_FALLBACK_MODELS": "", "RAG_MODEL_PRICING_JSON": "{}"}))
        self.enterContext(patch.object(generation, "groq_keys", return_value=[]))
        set_deadline(time.monotonic() + 40)

    class GroqResponse:
        def __init__(self, status=200, body=None, lines=()):
            self.status_code, self.body, self.lines, self.text = status, body, lines, json.dumps(body or {})
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False
        def json(self):
            return self.body
        def iter_lines(self, decode_unicode=False):
            return iter(self.lines)

    def test_rate_limited_gemini_falls_back_to_groq_and_rotates_keys(self):
        gemini = Mock()
        gemini.generate_content.side_effect = RuntimeError("429 ResourceExhausted: quota")
        calls = []
        def post(url, json=None, headers=None, **kwargs):
            calls.append((headers["Authorization"], json))
            if len(calls) == 1:
                return self.GroqResponse(429, {"error": "rate limited"})
            return self.GroqResponse(body={"choices": [{"message": {"content": '{"ok": true}'}}],
                                           "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}})
        with patch.object(generation, "groq_keys", return_value=["k1", "k2"]), \
                patch.object(generation, "_groq_turn", iter([0])), \
                patch.object(generation.genai, "GenerativeModel", return_value=gemini), \
                patch.object(generation.requests, "post", side_effect=post), \
                patch.object(generation.time, "sleep"), \
                patch.dict(os.environ, {"GROQ_MODEL": "groq-model"}):
            result = generation.generate_content("prompt", model_name="primary",
                                                 generation_config={"response_mime_type": "application/json"})
        self.assertEqual(result.text, '{"ok": true}')
        self.assertEqual([auth for auth, _ in calls], ["Bearer k1", "Bearer k2"])
        self.assertEqual(calls[1][1]["model"], "groq-model")
        self.assertEqual(calls[1][1]["response_format"], {"type": "json_object"})
        models = obs.metrics_snapshot()["generation_models"]
        self.assertEqual(models["primary"]["failures"], 2)
        self.assertEqual(models["groq/groq-model"]["failures"], 1)
        self.assertEqual(models["groq/groq-model"]["total_tokens"], 10)

    def test_groq_tries_its_next_model_when_every_key_is_rate_limited(self):
        gemini = Mock()
        calls = []
        def post(url, json=None, headers=None, **kwargs):
            calls.append((json["model"], headers["Authorization"]))
            if json["model"] == "big":
                return self.GroqResponse(429, {"error": "TPM limit"})
            return self.GroqResponse(body={"choices": [{"message": {"content": "from small"}}]})
        with patch.object(generation, "groq_keys", return_value=["k1", "k2"]), \
                patch.object(generation, "_groq_turn", iter([1])), \
                patch.object(generation.genai, "GenerativeModel", return_value=gemini), \
                patch.object(generation.requests, "post", side_effect=post), \
                patch.dict(os.environ, {"LLM_PROVIDER": "groq", "GROQ_MODEL": "big",
                                        "GROQ_FALLBACK_MODELS": "small, big"}):
            self.assertEqual(generation.generate_content("prompt").text, "from small")
        self.assertEqual(calls, [("big", "Bearer k2"), ("big", "Bearer k1"), ("small", "Bearer k2")])
        gemini.generate_content.assert_not_called()

    def test_groq_fallback_streams_tokens(self):
        gemini = Mock()
        gemini.generate_content.side_effect = RuntimeError("503 unavailable")
        lines = ["", 'data: {"choices": [{"delta": {"content": "Hel"}}]}',
                 'data: {"choices": [{"delta": {"content": "lo"}}], "x_groq": {"usage": {"total_tokens": 4}}}',
                 "data: [DONE]"]
        tokens = []
        with patch.object(generation, "groq_keys", return_value=["k1"]), \
                patch.object(generation.genai, "GenerativeModel", return_value=gemini), \
                patch.object(generation.requests, "post", return_value=self.GroqResponse(lines=lines)) as post, \
                patch.object(generation.time, "sleep"):
            result = generation.generate_content("prompt", model_name="primary", on_token=tokens.append)
        self.assertEqual((result.text, tokens), ("Hello", ["Hel", "lo"]))
        self.assertTrue(post.call_args.kwargs["json"]["stream"])
        self.assertEqual(result.usage_metadata.total_token_count, 4)

    def test_groq_stream_is_utf8_and_citations_are_plain(self):
        import io, requests
        events = ['data: {"choices": [{"delta": {"content": "Coupled‑quintessence ΛCDM"}}]}',
                  'data: {"choices": [{"delta": {"content": " 【Source 1】."}}]}', "data: [DONE]"]
        raw = requests.Response()
        raw.status_code, raw.raw = 200, io.BytesIO("\n\n".join(events).encode("utf-8"))
        raw.headers["Content-Type"] = "text/event-stream"  # no charset, like Groq
        raw.encoding = requests.utils.get_encoding_from_headers(raw.headers)  # what requests picks: Latin-1
        tokens = []
        with patch.object(generation.requests, "post", return_value=raw), patch.dict(os.environ, {"LLM_PROVIDER": "groq"}), \
                patch.object(generation, "groq_keys", return_value=["k1"]):
            result = generation.generate_content("prompt", on_token=tokens.append)
        self.assertEqual(result.text, "Coupled-quintessence ΛCDM [Source 1].")
        self.assertEqual("".join(tokens), result.text)

    def test_groq_first_provider_skips_gemini_and_falls_back_to_it(self):
        gemini = Mock()
        gemini.generate_content.return_value = SimpleNamespace(text="from gemini", usage_metadata=None)
        ok = self.GroqResponse(body={"choices": [{"message": {"content": "from groq"}}]})
        with patch.object(generation, "groq_keys", return_value=["k1"]), \
                patch.object(generation.genai, "GenerativeModel", return_value=gemini), \
                patch.dict(os.environ, {"LLM_PROVIDER": "groq"}), patch.object(generation.time, "sleep"):
            with patch.object(generation.requests, "post", return_value=ok):
                self.assertEqual(generation.generate_content("prompt", model_name="m").text, "from groq")
            gemini.generate_content.assert_not_called()
            with patch.object(generation.requests, "post", return_value=self.GroqResponse(500, {"error": "down"})):
                self.assertEqual(generation.generate_content("prompt", model_name="m").text, "from gemini")
            gemini.generate_content.assert_called_once()

    def test_image_prompts_and_permanent_errors_never_reach_groq(self):
        gemini = Mock()
        gemini.generate_content.side_effect = RuntimeError("429 quota")
        with patch.object(generation, "groq_keys", return_value=["k1"]), \
                patch.object(generation.genai, "GenerativeModel", return_value=gemini), \
                patch.object(generation.requests, "post") as post, patch.object(generation.time, "sleep"):
            with self.assertRaises(RuntimeError):
                generation.generate_content(["describe", {"mime_type": "image/png", "data": b""}], model_name="m")
            gemini.generate_content.side_effect = ValueError("invalid request")
            with self.assertRaises(ValueError):
                generation.generate_content("prompt", model_name="m")
        post.assert_not_called()

    def test_request_id_reaches_worker_thread_and_response(self):
        def work(*args, **kwargs):
            obs.event("test_worker")
            return obs.request_id.get(), []
        with patch.object(app, "collection", object()), patch.object(app, "query_rag", side_effect=work):
            response = TestClient(app.app).post("/api/query", json={"query": "research"},
                                                headers={"X-Request-ID": "test-trace-123"})
        self.assertEqual(response.headers["X-Request-ID"], "test-trace-123")
        self.assertEqual(response.json()["answer"], "test-trace-123")

    def test_transient_failure_uses_configured_fallback_with_usage(self):
        primary, fallback = Mock(), Mock()
        primary.generate_content.side_effect = RuntimeError("503 unavailable")
        fallback.generate_content.return_value = SimpleNamespace(text="answer", usage_metadata=SimpleNamespace(
            prompt_token_count=100, candidates_token_count=50, total_token_count=150))
        with patch.dict(os.environ, {"LLM_FALLBACK_MODELS": "fallback", "RAG_MODEL_PRICING_JSON": json.dumps({
            "fallback": {"input_per_million": 2, "output_per_million": 4}})}), patch.object(
            generation.genai, "GenerativeModel", side_effect=lambda model_name: primary if model_name == "primary" else fallback
        ), patch.object(generation.time, "sleep"):
            result = generation.generate_content("prompt", model_name="primary")
        self.assertEqual(result.text, "answer")
        metrics = obs.metrics_snapshot()
        self.assertEqual(metrics["generation_models"]["primary"]["failures"], 2)
        self.assertEqual(metrics["generation_models"]["fallback"]["total_tokens"], 150)
        self.assertAlmostEqual(metrics["generation_models"]["fallback"]["estimated_cost_usd"], 0.0004)

    def test_permanent_error_is_not_retried_and_unpriced_cost_is_unknown(self):
        model = Mock()
        model.generate_content.side_effect = ValueError("invalid request")
        with patch.object(generation.genai, "GenerativeModel", return_value=model):
            with self.assertRaises(ValueError):
                generation.generate_content("prompt", model_name="primary")
        model.generate_content.assert_called_once()
        self.assertIsNone(obs.metrics_snapshot()["generation_models"]["primary"]["estimated_cost_usd"])

    def test_alerts_and_deadline_are_enforced(self):
        for _ in range(5):
            obs.record_failure("test", "Unavailable")
        self.assertEqual(obs.metrics_snapshot()["active_alerts"][0]["name"], "elevated_errors")
        set_deadline(time.monotonic() - 1)
        with patch.object(generation.genai, "GenerativeModel") as model:
            with self.assertRaises(TimeoutError):
                generation.generate_content("prompt")
        model.assert_not_called()

    @staticmethod
    def text_chunk(text):
        return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(
            parts=[SimpleNamespace(text=text)]))])

    def test_stream_forwards_text_before_completion_and_records_final_usage(self):
        received = []
        def chunks():
            yield self.text_chunk("First ")
            self.assertEqual(received, ["First "])
            yield self.text_chunk("answer")
            yield SimpleNamespace(candidates=[])  # Usage-only chunks have no text.
        usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=5, total_token_count=15)
        class Response:
            usage_metadata = usage
            def __iter__(self):
                return chunks()
        model = Mock()
        model.generate_content.return_value = Response()
        with patch.object(generation.genai, "GenerativeModel", return_value=model):
            result = generation.generate_content("prompt", model_name="primary", on_token=received.append)
        self.assertEqual(result.text, "First answer")
        self.assertEqual(received, ["First ", "answer"])
        self.assertTrue(model.generate_content.call_args.kwargs["stream"])
        self.assertEqual(obs.metrics_snapshot()["generation_models"]["primary"]["total_tokens"], 15)

    def test_stream_failure_before_text_can_use_fallback(self):
        def failed_stream():
            raise RuntimeError("503 unavailable")
            yield
        primary, fallback = Mock(), Mock()
        primary.generate_content.side_effect = lambda *a, **k: failed_stream()
        fallback.generate_content.return_value = type("Response", (), {
            "__iter__": lambda stream: iter([self.text_chunk("Fallback answer")]), "usage_metadata": None})()
        received = []
        with patch.dict(os.environ, {"LLM_FALLBACK_MODELS": "fallback"}), patch.object(
            generation.genai, "GenerativeModel", side_effect=lambda model_name: primary if model_name == "primary" else fallback
        ), patch.object(generation.time, "sleep"):
            answer = generation.generate_content("prompt", model_name="primary", on_token=received.append)
        self.assertEqual(answer.text, "Fallback answer")
        self.assertEqual(received, ["Fallback answer"])
        self.assertEqual(primary.generate_content.call_count, 2)

    def test_partial_stream_is_not_retried_or_combined_with_fallback(self):
        def interrupted():
            yield self.text_chunk("Unfinished ")
            raise RuntimeError("503 unavailable")
        model = Mock()
        model.generate_content.return_value = type("Response", (), {
            "__iter__": lambda stream: interrupted(), "usage_metadata": None})()
        received = []
        with patch.dict(os.environ, {"LLM_FALLBACK_MODELS": "fallback"}), patch.object(
            generation.genai, "GenerativeModel", return_value=model
        ) as create:
            with self.assertRaises(generation.StreamInterruptedError):
                generation.generate_content("prompt", model_name="primary", on_token=received.append)
        self.assertEqual(received, ["Unfinished "])
        create.assert_called_once_with(model_name="primary")
        model.generate_content.assert_called_once()

    def test_installed_gemini_sdk_stream_shapes_and_usage_are_supported(self):
        from google.generativeai import protos
        from google.generativeai.types import GenerateContentResponse
        def chunk(text):
            return protos.GenerateContentResponse(candidates=[protos.Candidate(
                content=protos.Content(parts=[protos.Part(text=text)]))])
        stream = GenerateContentResponse.from_iterator(iter([
            chunk("First "), chunk("answer"), protos.GenerateContentResponse(
                usage_metadata={"prompt_token_count": 10, "candidates_token_count": 5, "total_token_count": 15})]))
        model = Mock()
        model.generate_content.return_value = stream
        received = []
        with patch.object(generation.genai, "GenerativeModel", return_value=model):
            result = generation.generate_content("prompt", model_name="primary", on_token=received.append)
        self.assertEqual(received, ["First ", "answer"])
        self.assertEqual(result.text, "First answer")
        self.assertEqual(result.usage_metadata.total_token_count, 15)

    def test_deadline_mid_stream_keeps_late_tokens_out_of_the_answer(self):
        def chunks():
            yield self.text_chunk("First ")
            set_deadline(time.monotonic() - 1)
            yield self.text_chunk("too late")
        model = Mock()
        model.generate_content.return_value = type("Response", (), {
            "__iter__": lambda stream: chunks(), "usage_metadata": None})()
        received = []
        with patch.object(generation.genai, "GenerativeModel", return_value=model):
            with self.assertRaises(generation.StreamInterruptedError):
                generation.generate_content("prompt", model_name="primary", on_token=received.append)
        self.assertEqual(received, ["First "])
