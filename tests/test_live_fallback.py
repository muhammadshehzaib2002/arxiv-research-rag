import unittest
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag_system import query_rag
from rag_system.query_policy import set_deadline


class EmptyLocalSearchTests(unittest.TestCase):
    def setUp(self):
        cache = Mock()
        cache.lookup.return_value = (False, None, [], 0.0, None)
        self.enterContext(patch.object(query_rag, "get_semantic_cache", return_value=cache))
        self.enterContext(patch.object(query_rag, "EMBEDDING_PROVIDER", "local"))
        self.enterContext(patch.object(query_rag, "RAG_SPARSE_ONLY", False))
        self.enterContext(patch.object(query_rag.os.path, "exists", return_value=True))
        self.enterContext(patch.object(query_rag, "search_fts", return_value=[]))
        self.enterContext(patch.object(
            query_rag, "get_reranker", side_effect=AssertionError("No local candidates to rerank")
        ))
        self.collection = Mock()
        self.collection.query.return_value = {"documents": [[]]}
        self.fallback = self.enterContext(patch.object(query_rag, "fallback_to_live_mcp"))

    def test_empty_local_search_returns_live_answer(self):
        live_sources = [{"title": "Live research paper", "is_live_mcp": True}]
        self.fallback.return_value = ("Answer from live research", live_sources)
        progress = Mock()

        result = query_rag.query_rag(
            self.collection, "Find papers about quantum computing", progress=progress
        )

        self.assertEqual(result, ("Answer from live research", live_sources))
        self.collection.query.assert_called_once()
        self.fallback.assert_called_once()
        self.assertEqual(self.fallback.call_args.args[:4], (
            "Find papers about quantum computing",
            "Find papers about quantum computing",
            3,
            None,
        ))
        self.assertEqual(self.fallback.call_args.kwargs, {
            "reason": "No Matching Local Documents", "progress": progress,
        })

    def test_empty_local_search_respects_disabled_fallback(self):
        answer, sources = query_rag.query_rag(
            self.collection, "Find papers about quantum computing", enable_mcp_fallback=False
        )

        self.fallback.assert_not_called()
        self.assertEqual(answer, "No relevant papers found matching your query or filters.")
        self.assertEqual(sources, [])

    def test_stream_callbacks_reach_live_fallback_when_local_search_is_empty(self):
        self.fallback.return_value = ("Live answer", [])
        on_token, on_sources = Mock(), Mock()
        query_rag.query_rag(self.collection, "Find papers about quantum computing",
                            on_token=on_token, on_sources=on_sources)
        self.assertIs(self.fallback.call_args.kwargs["on_token"], on_token)
        self.assertIs(self.fallback.call_args.kwargs["on_sources"], on_sources)

    def test_empty_local_search_respects_research_gate(self):
        answer, sources = query_rag.query_rag(self.collection, "What is your favorite food?")

        self.fallback.assert_not_called()
        self.assertEqual(answer, "No relevant papers found matching your query or filters.")
        self.assertEqual(sources, [])

    def test_empty_live_search_returns_no_results(self):
        self.fallback.return_value = (None, None)

        answer, sources = query_rag.query_rag(
            self.collection, "Find papers about quantum computing"
        )

        self.fallback.assert_called_once()
        self.assertEqual(answer, "No relevant papers found matching your query or filters.")
        self.assertEqual(sources, [])


class LiveGenerationStreamingTests(unittest.TestCase):
    def test_live_generation_streams_and_propagates_incomplete_answers(self):
        from rag_system import mcp_client
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                set_deadline(time.monotonic() + 30)
                client = Mock()
                client.fetch_live_papers.return_value = [{"paper_id": "p"}]
                sources = [{"index": 1, "title": "Live paper"}]
                client.format_live_context.return_value = (["Live paper evidence"], sources)
                events = []
                def generate(prompt, on_token, **kwargs):
                    self.assertIn("Live paper evidence", prompt)
                    self.assertEqual(events[0], sources)
                    on_token("Live answer")
                    if interrupted:
                        raise query_rag.StreamInterruptedError("Stream interrupted")
                    return SimpleNamespace(text="Live answer")
                with patch.object(mcp_client, "get_mcp_client", return_value=client), patch.object(
                    mcp_client, "trigger_background_ingest"
                ) as ingest, patch.object(query_rag, "generate_content", side_effect=generate):
                    def run():
                        return query_rag.fallback_to_live_mcp("research", "research", 3, None, time.time(),
                                                            on_token=events.append, on_sources=events.append)
                    if interrupted:
                        with self.assertRaises(query_rag.StreamInterruptedError):
                            run()
                        ingest.assert_not_called()
                    else:
                        self.assertEqual(run(), ("Live answer", sources))
                        ingest.assert_called_once_with("p")
                self.assertEqual(events, [sources, "Live answer"])


if __name__ == "__main__":
    unittest.main()
