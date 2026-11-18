import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from rag_system import app, embeddings, query_rag, semantic_cache
from rag_system.knowledge_graph import AcademicKnowledgeGraph


class QueryPreparationTests(unittest.TestCase):
    def run_query(self, history=None, kg=None, on_token=None, on_sources=None, generate=None, cache=None):
        cache = cache or Mock()
        vector = np.array([1.0, 0.0], dtype=np.float32)
        cache.get_embedding.return_value = vector
        cache.lookup.return_value = (False, None, [], 0.0, None)
        collection = Mock()
        collection.query.return_value = {
            "documents": [["Paper evidence"]], "ids": [["p_c0"]], "distances": [[0.1]],
            "metadatas": [[{"paper_id": "p", "title": "Paper"}]],
        }
        reranker = SimpleNamespace(is_active=True, rerank=lambda q, passages: [dict(
            passages[0], score=0.99, relevance_score=0.99, reranker_provider="flashrank")])
        with ExitStack() as stack:
            for name, value in (
                ("get_semantic_cache", Mock(return_value=cache)),
                ("get_reranker", Mock(return_value=reranker)),
                ("get_parent_contexts", Mock(return_value={})),
                ("get_knowledge_graph", Mock(return_value=kg or SimpleNamespace(is_loaded=False))),
                ("search_fts", Mock(return_value=[])),
                ("generate_content", generate or Mock(return_value=SimpleNamespace(text="Grounded answer"))),
                ("rephrase_query_with_history", Mock(return_value="Explain Paper B limitations")),
                ("EMBEDDING_PROVIDER", "local"), ("RAG_SPARSE_ONLY", False),
            ):
                stack.enter_context(patch.object(query_rag, name, value))
            stack.enter_context(patch.object(query_rag.os.path, "exists", return_value=True))
            with self.assertLogs("rag.events", level="INFO") as logs:
                result = query_rag.query_rag(collection, "Explain research evidence", chat_history=history,
                                             enable_mcp_fallback=False, on_token=on_token, on_sources=on_sources)
        self.assertEqual(result[0], "Grounded answer")
        return cache, collection, vector, logs.output

    def test_grounded_answer_streams_sources_first_and_caches_only_complete_text(self):
        events = []
        def generate(prompt, on_token, **kwargs):
            self.assertIn("Paper evidence", prompt)
            self.assertEqual(events[0][0], "sources")
            on_token("Grounded ")
            on_token("answer")
            return SimpleNamespace(text="Grounded answer")
        cache, _, _, _ = self.run_query(
            generate=generate, on_token=lambda text: events.append(("delta", text)),
            on_sources=lambda sources: events.append(("sources", sources)))
        self.assertEqual([event[0] for event in events], ["sources", "delta", "delta"])
        self.assertEqual(cache.store.call_args.args[1], "Grounded answer")
        self.assertEqual(cache.store.call_args.args[2], events[0][1])

    def test_interrupted_answer_is_never_cached(self):
        cache = Mock()
        generate = Mock(side_effect=query_rag.StreamInterruptedError("Stream interrupted"))
        with self.assertRaises(query_rag.StreamInterruptedError):
            self.run_query(cache=cache, generate=generate, on_token=lambda text: None)
        cache.store.assert_not_called()

    def test_generation_errors_do_not_become_successful_stream_results(self):
        for error in (TimeoutError("provider timeout"), RuntimeError("provider unavailable")):
            with self.subTest(error=error):
                cache = Mock()
                with self.assertRaises(type(error)):
                    self.run_query(cache=cache, generate=Mock(side_effect=error), on_token=lambda text: None)
                cache.store.assert_not_called()

    def test_one_local_embedding_is_reused_by_cache_and_dense_retrieval(self):
        cache, collection, vector, _ = self.run_query()
        cache.get_embedding.assert_called_once_with("Explain research evidence")
        self.assertIs(cache.lookup.call_args.kwargs["query_embedding"], vector)
        self.assertIs(collection.query.call_args.kwargs["query_embeddings"][0], vector)
        self.assertNotIn("query_texts", collection.query.call_args.kwargs)
        self.assertIs(cache.store.call_args.kwargs["query_embedding"], vector)

    def test_follow_up_embeds_only_the_resolved_question(self):
        cache, collection, vector, _ = self.run_query(history=[{"role": "user", "content": "Explain Paper B"}])
        cache.get_embedding.assert_called_once_with("Explain Paper B limitations")
        cache.lookup.assert_not_called()
        cache.store.assert_not_called()
        self.assertIs(collection.query.call_args.kwargs["query_embeddings"][0], vector)

    def test_graph_traversal_is_shared_by_prompt_and_sources(self):
        network = {"citations_out": [], "cited_by": [], "top_collaborators": []}
        kg = SimpleNamespace(is_loaded=True, get_paper_network=Mock(return_value=network),
                             get_graph_context_for_rag=Mock(return_value="Citation context"))
        self.run_query(kg=kg)
        kg.get_paper_network.assert_called_once_with("p")
        kg.get_graph_context_for_rag.assert_called_once_with(["p"], networks={"p": network})

    def test_stage_logs_cover_preparation_before_generation(self):
        _, _, _, logs = self.run_query()
        records = [json.loads(line.split(":", 2)[2]) for line in logs]
        completed = {entry["stage"] for entry in records if entry["event"] == "pipeline_stage"}
        self.assertTrue({"cache_init", "embedding", "cache_lookup", "dense_search", "sparse_search",
                         "reranker_init", "reranking", "parent_context", "graph_enrichment"} <= completed)
        for entry in records:
            if entry["event"] == "pipeline_stage":
                self.assertTrue(any(start["event"] == "pipeline_stage_started" and
                                    start["stage"] == entry["stage"] for start in records))

    def test_collection_and_cache_share_the_same_local_model_instance(self):
        encoder, client = Mock(), Mock()
        with tempfile.TemporaryDirectory() as folder, patch.object(
            embeddings, "_local_embedding_function", None
        ), patch("chromadb.utils.embedding_functions.DefaultEmbeddingFunction", return_value=encoder) as create, patch.object(
            query_rag, "EMBEDDING_PROVIDER", "local"
        ), patch.object(semantic_cache, "EMBEDDING_PROVIDER", "local"), patch.object(
            query_rag, "GEMINI_API_KEY", "test-key"
        ), patch.object(query_rag.genai, "configure"), patch.object(
            query_rag.chromadb, "PersistentClient", return_value=client
        ), patch.object(query_rag.os.path, "exists", return_value=True):
            cache = semantic_cache.SemanticCache(str(Path(folder) / "cache.json"), version_fn=lambda: "v1")
            query_rag.init_services()
            self.assertIs(cache._get_embedding_function(), client.get_collection.call_args.kwargs["embedding_function"])
            create.assert_called_once_with()

    def test_startup_warms_in_process_without_calling_cloud_reranking(self):
        for provider in ("cohere", "flashrank"):
            encoder = Mock()
            reranker = SimpleNamespace(provider=provider, rerank=Mock())
            with patch.object(query_rag, "EMBEDDING_PROVIDER", "local"), patch.object(
                query_rag, "get_local_embedding_function", return_value=encoder
            ), patch.object(query_rag, "get_reranker", return_value=reranker), patch.object(
                query_rag, "get_knowledge_graph"
            ) as graph:
                query_rag.warm_query_models()
            encoder.assert_called_once_with(["startup check"])
            graph.assert_called_once_with()
            self.assertEqual(reranker.rerank.call_count, int(provider == "flashrank"))
        # With Cohere active, the local fallback model is warmed directly, not through Cohere.
        local = Mock()
        reranker = SimpleNamespace(provider="cohere", rerank=Mock(), sentence_transformers_client=local)
        with patch.object(query_rag, "EMBEDDING_PROVIDER", "local"), patch.object(
            query_rag, "get_local_embedding_function", return_value=Mock()
        ), patch.object(query_rag, "get_reranker", return_value=reranker), patch.object(query_rag, "get_knowledge_graph"):
            query_rag.warm_query_models()
        reranker.rerank.assert_not_called()
        local.predict.assert_called_once()

    def test_web_startup_prepares_models_before_accepting_queries(self):
        with patch.object(app, "collection", None), patch.object(app, "init_services", return_value=object()), patch.object(
            app, "warm_query_models"
        ) as warm, patch.object(app.os.path, "exists", return_value=True), patch.dict(
            os.environ, {"RAG_WARM_QUERY_MODELS": "1"}
        ):
            app.startup_event()
            warm.assert_called_once_with()


class LeanGraphTests(unittest.TestCase):
    def test_default_graph_preserves_citations_and_collaborators_without_loading_coauthor_map(self):
        paper = lambda title, authors: dict(title=title, authors=authors, categories=["cs.AI"],
                                            published="2026-01-01", pdf_url="https://example.com/p.pdf")
        data = {
            "papers": {"p": paper("Paper", ["A", "B"]), "q": paper("Related", ["A", "C"])},
            "authors": {"A": ["p", "q"], "B": ["p"], "C": ["q"]},
            "categories": {"cs.AI": ["p", "q"]},
            "citations_out": {"p": ["q"]}, "citations_in": {"q": ["p"]},
            "co_authors": {"A": {"B": 1, "C": 1}, "B": {"A": 1}, "C": {"A": 1}},
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "graph.json"
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            with patch.dict(os.environ, {"GRAPH_LOAD_CO_AUTHORS": "1"}):
                full = AcademicKnowledgeGraph(str(path))
            with patch.dict(os.environ, {}):
                os.environ.pop("GRAPH_LOAD_CO_AUTHORS", None)
                lean = AcademicKnowledgeGraph(str(path))
            self.assertTrue(lean.is_loaded)
            self.assertFalse(lean.co_authors)
            self.assertEqual(lean.get_paper_network("p"), full.get_paper_network("p"))
            self.assertEqual(lean.get_graph_context_for_rag(["p"]), full.get_graph_context_for_rag(["p"]))
            networks = {"p": lean.get_paper_network("p")}
            with patch.object(lean, "get_paper_network", side_effect=AssertionError("duplicate traversal")):
                self.assertEqual(lean.get_graph_context_for_rag(["p"], networks=networks),
                                 full.get_graph_context_for_rag(["p"]))
            # Previously saved compact JSON must still work under the new default.
            path.write_text(json.dumps(data), encoding="utf-8")
            with patch.dict(os.environ, {"GRAPH_LOAD_CO_AUTHORS": "0"}):
                compact = AcademicKnowledgeGraph(str(path))
            self.assertEqual(compact.get_paper_network("p"), full.get_paper_network("p"))
            self.assertFalse(compact.co_authors)


if __name__ == "__main__":
    unittest.main()
