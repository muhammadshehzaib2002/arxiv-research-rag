import os
import sqlite3
import tempfile
import unittest
from collections import OrderedDict
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_system import accounts, security
from rag_system.app import app

BASE = "https://arxiv.example"
PASSWORD = "correct horse battery"


class AccountTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.database = Path(directory) / "app.db"
        self.enterContext(patch.dict(os.environ, {
            "RAG_AUTH_MODE": "public", "RAG_API_TOKEN": "administrator-token",
            "RAG_RATE_LIMIT_PER_MINUTE": "1000", "RAG_APP_DB": str(self.database),
        }))
        self.enterContext(patch.object(security, "_buckets", OrderedDict()))

    def client(self, email=None):
        client = TestClient(app, base_url=BASE)
        if email:
            response = client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
            self.assertEqual(response.status_code, 201, response.text)
        return client

    def test_visitors_can_use_the_site_without_an_account(self):
        client = self.client()
        self.assertEqual(client.get("/api/auth/me").json(), {"user": None})
        response = client.get("/api/conversations")
        self.assertEqual(response.status_code, 401)
        self.assertNotIn("www-authenticate", response.headers,
                         "A missing session must not ask the browser for the administrator token.")
        with patch("rag_system.app.os.path.exists", return_value=False):
            self.assertEqual(client.post("/api/query/stream", json={"query": "hello"}).status_code, 200)

    def test_register_sign_in_and_sign_out(self):
        client = self.client("Ada@Example.com ")
        self.assertTrue(client.cookies.get(accounts.SESSION_COOKIE))
        self.assertEqual(client.get("/api/auth/me").json()["user"]["email"], "ada@example.com")
        set_cookie = client.post("/api/auth/login", json={"email": "ada@example.com", "password": PASSWORD}).headers["set-cookie"]
        for flag in ("HttpOnly", "Secure", "SameSite=lax"):
            self.assertIn(flag.lower(), set_cookie.lower())
        cookie = client.cookies.get(accounts.SESSION_COOKIE)

        duplicate = self.client().post("/api/auth/register", json={"email": "ada@example.com", "password": PASSWORD})
        self.assertEqual(duplicate.status_code, 409)
        short = self.client().post("/api/auth/register", json={"email": "bob@example.com", "password": "short"})
        self.assertEqual(short.status_code, 422)
        wrong = self.client().post("/api/auth/login", json={"email": "ada@example.com", "password": "wrong password"})
        self.assertEqual(wrong.status_code, 401)
        unknown = self.client().post("/api/auth/login", json={"email": "nobody@example.com", "password": PASSWORD})
        self.assertEqual(unknown.status_code, 401)

        with closing(sqlite3.connect(self.database)) as database:
            stored = database.execute("SELECT password_hash FROM users").fetchone()[0]
        self.assertTrue(stored.startswith("scrypt$"))
        self.assertNotIn(PASSWORD, stored)

        self.assertEqual(client.post("/api/auth/logout").status_code, 204)
        stale = TestClient(app, base_url=BASE, cookies={accounts.SESSION_COOKIE: cookie})
        self.assertEqual(stale.get("/api/auth/me").json(), {"user": None})

    def test_conversation_lifecycle(self):
        client = self.client("ada@example.com")
        first = client.post("/api/conversations", json={"title": "  What is   RAG? "}).json()
        self.assertEqual(first["title"], "What is RAG?")
        second = client.post("/api/conversations", json={"title": "Second"}).json()
        turn = {
            "question": "What is RAG?", "answer": "Retrieval plus generation [Source 1].", "deep_research": True,
            "sources": [{"index": 1, "title": "Paper A", "authors": ["Alice"], "page_start": 3,
                         "relevance_score": 0.9, "text": "raw passage is not stored"}],
            "verification": {"status": "verified", "claims_checked": 2},
        }
        self.assertEqual(client.post(f"/api/conversations/{first['id']}/turns", json=turn).status_code, 201)

        listed = client.get("/api/conversations").json()["conversations"]
        self.assertEqual([item["id"] for item in listed], [first["id"], second["id"]],
                         "The chat with the newest message is listed first.")
        saved = client.get(f"/api/conversations/{first['id']}").json()
        self.assertEqual([message["role"] for message in saved["messages"]], ["user", "assistant"])
        answer = saved["messages"][1]
        self.assertEqual(answer["content"], turn["answer"])
        self.assertEqual(answer["sources"], [{"index": 1, "title": "Paper A", "authors": ["Alice"],
                                              "page_start": 3, "relevance_score": 0.9}])
        self.assertEqual(answer["verification"]["status"], "verified")
        self.assertTrue(answer["deep_research"])

        self.assertEqual(client.patch(f"/api/conversations/{first['id']}", json={"title": "Renamed"}).status_code, 200)
        self.assertEqual(client.get(f"/api/conversations/{first['id']}").json()["title"], "Renamed")
        self.assertEqual(client.delete(f"/api/conversations/{first['id']}").status_code, 204)
        self.assertEqual(client.get(f"/api/conversations/{first['id']}").status_code, 404)
        self.assertEqual(client.get("/api/conversations/not-an-id").status_code, 422)

    def test_users_cannot_reach_each_others_chats(self):
        ada = self.client("ada@example.com")
        eve = self.client("eve@example.com")
        chat = ada.post("/api/conversations", json={"title": "Private"}).json()["id"]
        turn = {"question": "q", "answer": "a"}
        self.assertEqual(eve.get("/api/conversations").json()["conversations"], [])
        self.assertEqual(eve.get(f"/api/conversations/{chat}").status_code, 404)
        self.assertEqual(eve.patch(f"/api/conversations/{chat}", json={"title": "Mine"}).status_code, 404)
        self.assertEqual(eve.post(f"/api/conversations/{chat}/turns", json=turn).status_code, 404)
        self.assertEqual(eve.delete(f"/api/conversations/{chat}").status_code, 404)
        self.assertEqual(ada.get(f"/api/conversations/{chat}").json()["title"], "Private")

    def test_cross_site_changes_are_refused(self):
        client = self.client("ada@example.com")
        evil = client.post("/api/conversations", json={"title": "x"}, headers={"Origin": "https://evil.example"})
        self.assertEqual(evil.status_code, 403)
        fetch = client.post("/api/conversations", json={"title": "x"}, headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(fetch.status_code, 403)
        same = client.post("/api/conversations", json={"title": "x"}, headers={"Origin": BASE})
        self.assertEqual(same.status_code, 201)

    def test_sign_in_attempts_are_rate_limited(self):
        client = self.client()
        statuses = [client.post("/api/auth/login", json={"email": "a@example.com", "password": "wrong password"}).status_code
                    for _ in range(11)]
        self.assertEqual(statuses[:10], [401] * 10)
        self.assertEqual(statuses[10], 429)

    def test_long_reports_can_be_saved_but_other_bodies_stay_small(self):
        client = self.client("ada@example.com")
        chat = client.post("/api/conversations", json={"title": "Report"}).json()["id"]
        report = {"question": "q", "answer": "x" * 90_000}
        self.assertEqual(client.post(f"/api/conversations/{chat}/turns", json=report).status_code, 201)
        too_big = client.post("/api/conversations", json={"title": "t", "padding": "x" * 70_000})
        self.assertEqual(too_big.status_code, 413)


if __name__ == "__main__":
    unittest.main()
