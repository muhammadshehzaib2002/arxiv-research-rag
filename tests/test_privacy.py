import io
import json
import logging
import os
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_system import accounts, observability, security
from rag_system.app import ChatMessage, QueryRequest, app
from rag_system.privacy import redact, redact_value

BASE = "https://arxiv.example"


class RedactionTests(unittest.TestCase):
    def test_personal_data_and_secrets_are_masked(self):
        cases = {
            "write to ada.lovelace+rag@example.co.uk today": "write to [REDACTED_EMAIL] today",
            "call +92 300 1234567 please": "call [REDACTED_PHONE] please",
            "my number is 0300-1234567": "my number is [REDACTED_PHONE]",
            "office (555) 123-4567": "office [REDACTED_PHONE]",
            "dial 555-123-4567": "dial [REDACTED_PHONE]",
            "card 4111 1111 1111 1111 expires": "card [REDACTED_CARD] expires",
            "CNIC 35202-1234567-1": "CNIC [REDACTED_ID]",
            "ssn 123-45-6789": "ssn [REDACTED_ID]",
            "key gsk_abcdefghijklmnopqrstuvwxyz123456": "key [REDACTED_SECRET]",
            "use sk-proj-ABCDEFGHIJKLMNOPQRSTUVWX": "use [REDACTED_SECRET]",
            "AIzaSyA1234567890abcdefghijklmnopqrstuv works": "[REDACTED_SECRET] works",
            "Authorization: Bearer abcdef0123456789abcdef": "Authorization: Bearer [REDACTED_SECRET]",
            "api_key=hunter2hunter2 and password: 'p@ss word'":
                "api_key=[REDACTED_SECRET] and password: [REDACTED_SECRET]",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(redact(text), expected)

    def test_research_text_is_left_alone(self):
        untouched = [
            "Summarize arXiv 2401.12345 and arXiv:2310.06825v2",
            "Compare hidden sizes 512 768 1024 2048 across models",
            "Results from 2019-2023 on doi 10.1145/3292500.3330701",
            "BERT has 110000000 parameters; GPT-3 has 175B",
            "accuracy improved by +1.5 points to 92.3%",
            "a 4111 1111 1111 1112 number that fails the Luhn check",
            "How does password hashing with scrypt work?",
        ]
        for text in untouched:
            with self.subTest(text=text):
                self.assertEqual(redact(text), text)

    def test_redaction_can_be_turned_off(self):
        with patch.dict(os.environ, {"RAG_REDACT_PII": "0"}):
            self.assertEqual(redact("ada@example.com"), "ada@example.com")

    def test_nested_values_and_non_strings(self):
        value = {"detail": "from ada@example.com", "count": 3, "items": ["0300-1234567", None]}
        self.assertEqual(redact_value(value), {"detail": "from [REDACTED_EMAIL]", "count": 3,
                                               "items": ["[REDACTED_PHONE]", None]})
        self.assertIsNone(redact(None))


class BoundaryTests(unittest.TestCase):
    def test_questions_and_history_are_masked_before_the_pipeline(self):
        request = QueryRequest(query="papers by ada@example.com on RAG",
                               chat_history=[ChatMessage(role="user", content="I am at 0300-1234567")])
        self.assertEqual(request.query, "papers by [REDACTED_EMAIL] on RAG")
        self.assertEqual(request.history_dicts()[0]["content"], "I am at [REDACTED_PHONE]")

    def test_log_events_are_masked(self):
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        observability.logger.addHandler(handler)
        try:
            observability.event("groq_rejected", detail="prompt echoed ada@example.com gsk_abcdefghijklmnopqrstuvwxyz1")
        finally:
            observability.logger.removeHandler(handler)
        logged = json.loads(stream.getvalue().strip().splitlines()[-1])
        self.assertEqual(logged["detail"], "prompt echoed [REDACTED_EMAIL] [REDACTED_SECRET]")

    def test_streamed_answers_and_saved_chats_are_masked(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {
            "RAG_AUTH_MODE": "public", "RAG_API_TOKEN": "administrator-token",
            "RAG_RATE_LIMIT_PER_MINUTE": "1000", "RAG_APP_DB": str(Path(directory) / "app.db"),
        }))
        self.enterContext(patch.object(security, "_buckets", OrderedDict()))
        seen = {}

        def fake_query(collection, query, **kwargs):
            seen["query"] = query
            kwargs["on_token"]("Contact ada@example.com")
            return "Contact ada@example.com for the dataset.", []

        client = TestClient(app, base_url=BASE)
        with patch("rag_system.app.collection", object()), patch("rag_system.app.query_rag", fake_query):
            lines = client.post("/api/query/stream", json={"query": "Who maintains it? I am bob@example.org"}).text
        result = [json.loads(line) for line in lines.splitlines() if line][-1]
        self.assertEqual(seen["query"], "Who maintains it? I am [REDACTED_EMAIL]")
        self.assertEqual(result["type"], "result")
        self.assertEqual(result["answer"], "Contact [REDACTED_EMAIL] for the dataset.")

        client.post("/api/auth/register", json={"email": "ada@example.com", "password": "correct horse battery"})
        conversation = client.post("/api/conversations", json={"title": "Chat"}).json()["id"]
        saved = client.post(f"/api/conversations/{conversation}/turns", json={
            "question": "my card is 4111-1111-1111-1111", "answer": "Reach me at +44 20 7946 0958"})
        self.assertEqual(saved.status_code, 201, saved.text)
        messages = accounts.get_conversation(1, conversation)["messages"]
        self.assertEqual([m["content"] for m in messages],
                         ["my card is [REDACTED_CARD]", "Reach me at [REDACTED_PHONE]"])


class PrivacyNoticeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(security, "_buckets", OrderedDict()))

    def notice(self, **env):
        base = {"RAG_AUTH_MODE": "public", "RAG_API_TOKEN": "administrator-token",
                "RAG_RATE_LIMIT_PER_MINUTE": "1000", "GEMINI_API_KEY": "", "COHERE_API_KEY": "",
                "GROQ_API_KEY": "", "LLM_PROVIDER": "gemini", "EMBEDDING_PROVIDER": "gemini",
                "RAG_CHAT_RETENTION_DAYS": "180", "SEMANTIC_CACHE_TTL_SECONDS": "3600", "RAG_REDACT_PII": "1"}
        names = [f"GROQ_API_KEY{i}" for i in range(1, 10)]
        with patch.dict(os.environ, {**base, **{name: "" for name in names}, **env}):
            response = TestClient(app, base_url=BASE).get("/api/privacy")
        self.assertEqual(response.status_code, 200, "Visitors can read the notice without the administrator token.")
        return response.json()

    def test_notice_lists_only_configured_providers(self):
        info = self.notice(GEMINI_API_KEY="real-key", GROQ_API_KEY="groq-key", COHERE_API_KEY="cohere-key")
        self.assertEqual(info["providers"], [
            {"name": "Google Gemini", "purpose": "Writes answers; turns questions into search vectors."},
            {"name": "Groq", "purpose": "Backup answer model when Gemini is busy."},
            {"name": "Cohere", "purpose": "Ranks retrieved passages by relevance to the question."},
            {"name": "arXiv and Semantic Scholar",
             "purpose": "Searched with the question's topic words when the library has no good match."},
        ])
        self.assertEqual((info["redaction"], info["chat_retention_days"], info["session_days"],
                          info["answer_cache_minutes"]), (True, 180, 30, 60))

    def test_notice_follows_provider_order_and_settings(self):
        info = self.notice(GEMINI_API_KEY="your_gemini_api_key_here", GROQ_API_KEY="groq-key",
                           LLM_PROVIDER="groq", RAG_CHAT_RETENTION_DAYS="0", RAG_REDACT_PII="0")
        self.assertEqual([provider["name"] for provider in info["providers"]], ["Groq", "arXiv and Semantic Scholar"],
                         "A placeholder key is not a configured provider.")
        self.assertEqual(info["providers"][0]["purpose"], "Writes answers.")
        self.assertEqual((info["redaction"], info["chat_retention_days"]), (False, 0))
        backup = self.notice(GEMINI_API_KEY="real-key", GROQ_API_KEY="groq-key", LLM_PROVIDER="groq",
                             EMBEDDING_PROVIDER="local")
        self.assertEqual(backup["providers"][0], {"name": "Google Gemini", "purpose": "Backup answer model."})


if __name__ == "__main__":
    unittest.main()
