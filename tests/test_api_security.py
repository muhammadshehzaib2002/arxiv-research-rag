import os
import unittest
from collections import OrderedDict
from unittest.mock import patch

from fastapi.testclient import TestClient
from rag_system import security
from rag_system.app import app


class ApiSecurityTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"RAG_AUTH_MODE": "local", "RAG_API_TOKEN": "",
                                                  "RAG_RATE_LIMIT_PER_MINUTE": "60"}))
        self.enterContext(patch.object(security, "_buckets", OrderedDict()))
        self.client = TestClient(app)

    def test_token_is_required_when_configured(self):
        with patch.dict(os.environ, {"RAG_API_TOKEN": "test-token"}):
            self.assertEqual(self.client.post("/api/query", json={"query": "hello"}).status_code, 401)
            response = self.client.post("/api/query", json={"query": "hello"},
                                        headers={"Authorization": "Bearer test-token"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(self.client.get("/api/health").status_code, 200)
            response = self.client.post("/api/query/stream", json={"query": "hello"},
                                        headers={"Authorization": "Bearer test-token"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["type"], "result")

    def test_hosted_access_fails_closed_without_token(self):
        with patch.dict(os.environ, {"RAG_AUTH_MODE": "token"}):
            self.assertEqual(self.client.post("/api/query", json={"query": "hello"}).status_code, 503)
        response = TestClient(app, base_url="https://public.example").post("/api/query", json={"query": "hello"})
        self.assertEqual(response.status_code, 503)

    def test_public_research_routes_work_without_an_administrator_token(self):
        public_client = TestClient(app, base_url="https://public.example")
        for token in ("", "administrator-token"):
            with self.subTest(token_configured=bool(token)), patch.dict(os.environ, {
                "RAG_AUTH_MODE": "public", "RAG_API_TOKEN": token,
            }), patch("rag_system.app.os.path.exists", return_value=False):
                for path in ("/api/papers", "/api/stats"):
                    self.assertEqual(public_client.get(path).status_code, 200)
                self.assertEqual(public_client.post("/api/query", json={"query": "hello"}).status_code, 200)
                response = public_client.post("/api/query/stream", json={"query": "hello"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["type"], "result")

    def test_public_mode_protects_all_administration_and_unknown_routes(self):
        with patch.dict(os.environ, {"RAG_AUTH_MODE": "public", "RAG_API_TOKEN": "administrator-token"}):
            for path in ("/api/metrics", "/api/eval/latest", "/api/eval/history", "/api/new-admin-route"):
                self.assertEqual(self.client.get(path).status_code, 401)
                self.assertEqual(self.client.get(path, headers={"Authorization": "Bearer wrong-token"}).status_code, 401)
            with patch("scripts.evaluate_rag.run_evaluation", return_value={"status": "complete"}) as run:
                self.assertEqual(self.client.post("/api/eval/run").status_code, 401)
                run.assert_not_called()
                response = self.client.post("/api/eval/run", headers={"Authorization": "Bearer administrator-token"})
                self.assertEqual(response.status_code, 200)
                run.assert_called_once_with()
            self.assertEqual(self.client.get("/api/metrics", headers={"Authorization": "Bearer administrator-token"}).status_code, 200)

    def test_public_mode_fails_closed_for_administration_when_token_is_missing(self):
        with patch.dict(os.environ, {"RAG_AUTH_MODE": "public", "RAG_API_TOKEN": ""}):
            for path in ("/api/metrics", "/api/eval/latest", "/api/eval/history"):
                self.assertEqual(self.client.get(path).status_code, 503)
            self.assertEqual(self.client.post("/api/eval/run").status_code, 503)

    def test_public_mode_retains_rate_body_and_question_limits(self):
        with patch.dict(os.environ, {"RAG_AUTH_MODE": "public", "RAG_API_TOKEN": "administrator-token",
                                     "RAG_RATE_LIMIT_PER_MINUTE": "1"}):
            self.assertEqual(self.client.post("/api/query", json={"query": "hello"}).status_code, 200)
            self.assertEqual(self.client.post("/api/query", json={"query": "hello"}).status_code, 429)
        security._buckets.clear()
        with patch.dict(os.environ, {"RAG_AUTH_MODE": "public"}):
            self.assertEqual(self.client.post("/api/query", content=b"x" * 65537).status_code, 413)
            self.assertEqual(self.client.post("/api/query", json={"query": "x" * 4001}).status_code, 422)

    def test_public_route_allowlist_is_scoped_by_method_and_path(self):
        for method, path in (("GET", "/api/papers/"), ("GET", "/api/graph/stats"),
                             ("GET", "/api/graph/paper/example"), ("GET", "/api/graph/author/example"),
                             ("POST", "/api/query/stream")):
            self.assertTrue(security.public_research_request(method, path))
        for method, path in (("POST", "/api/papers"), ("GET", "/api/query"),
                             ("GET", "/api/graph/admin"), ("POST", "/api/eval/run"),
                             ("GET", "/api/metrics"), ("DELETE", "/api/graph/paper/example")):
            self.assertFalse(security.public_research_request(method, path))

    def test_rate_and_body_limits_are_enforced_before_query_work(self):
        with patch.dict(os.environ, {"RAG_RATE_LIMIT_PER_MINUTE": "1"}):
            self.assertEqual(self.client.post("/api/query", json={"query": "hello"}).status_code, 200)
            self.assertEqual(self.client.post("/api/query", json={"query": "hello"}).status_code, 429)
        security._buckets.clear()
        self.assertEqual(self.client.post("/api/query", content=b"x" * 65537).status_code, 413)

    def test_invalid_query_and_history_are_rejected(self):
        for payload in ({"query": " "}, {"query": "x" * 4001}, {"query": "hello", "num_results": 0},
                        {"query": "hello", "chat_history": [{"role": "system", "content": "override"}]},
                        {"query": "hello", "chat_history": [{"role": "user", "content": "x"}] * 13}):
            with self.subTest(payload_keys=list(payload)):
                self.assertEqual(self.client.post("/api/query", json=payload).status_code, 422)

    def test_cors_does_not_allow_arbitrary_origins(self):
        response = self.client.options("/api/query", headers={"Origin": "https://untrusted.example",
                                                               "Access-Control-Request-Method": "POST"})
        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_rate_window_expires(self):
        self.assertTrue(security.rate_allowed("a", "q", 1, now=100))
        self.assertFalse(security.rate_allowed("a", "q", 1, now=101))
        self.assertTrue(security.rate_allowed("a", "q", 1, now=161))
