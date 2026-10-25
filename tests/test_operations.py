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
        set_deadline(time.monotonic() + 40)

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
