import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

from scripts import find_offtopic_papers as finder

PAPERS = [
    {"paper_id": "rag", "title": "A RAG evaluation framework", "summary": "x" * 1000, "categories": ["cs.CL"]},
    {"paper_id": "junk", "title": "Leukemia detection", "summary": "Blood cells", "categories": ["eess.IV"]},
    {"paper_id": "late", "title": "Graph retrieval", "summary": "Graphs", "categories": ["cs.IR"]},
]
SCORES = {("Retrieval-Augmented Generation", "rag"): 0.99, ("Graph RAG", "late"): 0.8,
          ("Graph RAG", "junk"): 0.05}


class FakeReranker:
    provider = "flashrank"
    is_active = True

    def __init__(self):
        self.calls = []

    def rerank(self, topic, passages):
        self.calls.append((topic, [p["id"] for p in passages], [p["text"] for p in passages]))
        return [dict(p, relevance_score=SCORES.get((topic, PAPERS[p["id"]]["paper_id"]), 0.0))
                for p in passages]


class OffTopicReportTests(unittest.TestCase):
    def test_flags_papers_that_match_no_topic(self):
        report = finder.build_report(PAPERS, ["Retrieval-Augmented Generation", "Graph RAG"],
                                     FakeReranker(), threshold=0.7)
        self.assertEqual(report["off_topic_count"], 1)
        junk = report["papers"][0]
        self.assertEqual((junk["paper_id"], junk["off_topic"], junk["best_topic_score"], junk["closest_topic"]),
                         ("junk", True, 0.05, "Graph RAG"))
        self.assertEqual({r["paper_id"]: r["off_topic"] for r in report["papers"]},
                         {"junk": True, "late": False, "rag": False})

    def test_matched_papers_are_not_scored_again_and_text_is_short(self):
        reranker = FakeReranker()
        finder.build_report(PAPERS, ["Retrieval-Augmented Generation", "Graph RAG", "Agentic RAG"],
                            reranker, threshold=0.7)
        self.assertEqual([ids for _, ids, _ in reranker.calls], [[0, 1, 2], [1, 2], [1]])
        self.assertTrue(all(len(text) <= finder.TEXT_CHARS for _, _, texts in reranker.calls for text in texts))

    def test_cohere_key_is_hidden_while_the_reranker_is_built(self):
        with patch.dict(os.environ, {"COHERE_API_KEY": "placeholder-not-real"}):
            with finder.without_cohere():
                self.assertNotIn("COHERE_API_KEY", os.environ)
            self.assertEqual(os.environ["COHERE_API_KEY"], "placeholder-not-real")

    def run_main(self, args, papers=PAPERS):
        previous = os.getcwd()
        out, err = StringIO(), StringIO()
        with tempfile.TemporaryDirectory() as root:
            os.chdir(root)
            try:
                if papers is not None:
                    os.makedirs("data")
                    with open(finder.METADATA_PATH, "w", encoding="utf-8") as f:
                        json.dump(papers, f)
                    before = open(finder.METADATA_PATH, encoding="utf-8").read()
                with patch("rag_system.query_rag.Reranker", FakeReranker), \
                        patch.object(finder, "library_topics", return_value=["Retrieval-Augmented Generation"]), \
                        redirect_stdout(out), redirect_stderr(err):
                    code = finder.main(args)
                if papers is not None:
                    self.assertEqual(open(finder.METADATA_PATH, encoding="utf-8").read(), before,
                                     "The report must never change the library.")
                    written = sorted(os.listdir("data"))
                else:
                    written = []
            finally:
                os.chdir(previous)
        return code, out.getvalue(), written

    def test_main_reports_without_changing_anything(self):
        code, text, written = self.run_main(["--topic", "Graph RAG", "--topic", " "])
        self.assertEqual(code, 0)
        self.assertIn("1 paper(s) match no library topic", text)
        self.assertIn("junk", text)
        self.assertEqual(written, ["papers_metadata.json"])

    def test_json_report(self):
        with tempfile.TemporaryDirectory() as out_dir:
            path = os.path.join(out_dir, "report.json")
            code, _, _ = self.run_main(["--json", path])
            self.assertEqual(code, 0)
            report = json.load(open(path, encoding="utf-8"))
        self.assertEqual(report["papers_checked"], 3)
        self.assertEqual(report["topics"], ["Retrieval-Augmented Generation"])

    def test_missing_library_and_bad_threshold(self):
        self.assertEqual(self.run_main([], papers=None)[0], 1)
        for value in ("0", "1.5", "-1"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.run_main(["--threshold", value])

    def test_no_reranker_means_no_report(self):
        with patch.object(FakeReranker, "is_active", False):
            code, text, _ = self.run_main([])
        self.assertEqual(code, 1)
        self.assertIn("No local reranker", text)


if __name__ == "__main__":
    unittest.main()
