import json
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

from rag_system import academic_mcp_server as server


def result(paper_id, title):
    return SimpleNamespace(entry_id=f"http://arxiv.org/abs/{paper_id}", title=title, summary="Abstract\ntext",
                           authors=[SimpleNamespace(name="A. Author")], published=datetime(2025, 1, 2),
                           pdf_url=f"https://arxiv.org/pdf/{paper_id}", categories=["cs.LG"])


class FakeClient:
    """Stands in for arxiv.Client; answers each search string from a script."""
    instances = []

    def __init__(self, page_size=100, **kwargs):
        self.page_size, self.queries = page_size, []
        FakeClient.instances.append(self)

    def results(self, search):
        self.queries.append(search.query)
        return iter(self.answers.get(search.query, []))


class QueryKeywordTests(unittest.TestCase):
    def test_questions_become_required_topic_words_then_loose_ones(self):
        self.assertEqual(server.arxiv_queries("How are graph neural networks used for weather forecasting?"), [
            "all:graph AND all:neural AND all:networks AND all:weather AND all:forecasting",
            "graph neural networks weather forecasting",
        ])
        self.assertEqual(server.query_keywords("Compare RAG methods and their limitations in recent papers"), ["RAG"])

    def test_keywords_are_capped_deduplicated_and_keep_acronyms_and_hyphens(self):
        words = server.query_keywords("What is GPT-4 and C++ vs GPT-4 for multi-agent RAG retrieval evaluation benchmarks?")
        self.assertEqual(words, ["GPT-4", "C++", "multi-agent", "RAG", "retrieval", "evaluation"])
        self.assertEqual(len(server.query_keywords(" ".join(f"topic{i}" for i in range(20)))),
                         server.MAX_QUERY_KEYWORDS)

    def test_single_keyword_has_no_loose_retry(self):
        self.assertEqual(server.arxiv_queries("What is BERT?"), ["all:BERT"])

    def test_arxiv_syntax_and_keywordless_questions_pass_through(self):
        for query in ("ti:transformer AND au:vaswani", 'all:"retrieval augmented"', "cat:cs.CL", "what is it?"):
            with self.subTest(query=query):
                self.assertEqual(server.arxiv_queries(query), [query])


class SearchArxivTests(unittest.TestCase):
    def search(self, query, answers, max_results=3):
        FakeClient.instances.clear()
        FakeClient.answers = answers
        with patch.object(server.arxiv, "Client", FakeClient):
            payload = json.loads(server.search_arxiv(query, max_results))
        return payload, FakeClient.instances

    def test_strict_results_that_fill_the_request_skip_the_retry(self):
        strict = "all:graph AND all:weather"
        payload, clients = self.search("graph weather", {strict: [result(f"2501.0000{i}", "t") for i in range(5)]})
        self.assertEqual(payload["count"], 3)
        self.assertEqual(len(clients), 1, "One client keeps arXiv's pause between requests.")
        self.assertEqual(clients[0].queries, [strict])
        self.assertEqual(clients[0].page_size, 3, "Only as many results as needed are downloaded.")

    def test_loose_retry_tops_up_without_duplicates(self):
        payload, clients = self.search("graph weather", {
            "all:graph AND all:weather": [result("2501.00001", "Strict hit")],
            "graph weather": [result("2501.00001", "Strict hit"), result("2501.00002", "Loose hit")],
        })
        self.assertEqual([p["paper_id"] for p in payload["papers"]], ["2501.00001", "2501.00002"])
        self.assertEqual(clients[0].queries, ["all:graph AND all:weather", "graph weather"])
        self.assertEqual(payload["papers"][0]["summary"], "Abstract text")

    def test_no_results_and_errors_are_reported(self):
        payload, _ = self.search("graph weather", {})
        self.assertEqual((payload["status"], payload["papers"]), ("no_results", []))
        with patch.object(server.arxiv, "Client", side_effect=RuntimeError("arXiv down")):
            payload = json.loads(server.search_arxiv("graph weather"))
        self.assertEqual(payload["status"], "error")


if __name__ == "__main__":
    unittest.main()
