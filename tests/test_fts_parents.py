import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from rag_system import query_rag
from scripts.build_fts_index import build_index, parents_from_chunks

PARENT = "Full parent passage about patch-level retrieval in autoregressive image generation. " * 20


def legacy_chunk(index, parent_id="2506.06962v3_p0", parent_text=PARENT):
    return {"chunk_id": f"2506.06962v3_c{index}", "paper_id": "2506.06962v3", "title": "AR-RAG",
            "authors": ["A. Author"], "published": "2025-06-07", "total_pages": 12, "chunk_index": index,
            "word_count": 8, "parent_id": parent_id, "parent_text": parent_text, "pdf_url": "",
            "text": f"Child chunk {index} mentions autoregressive retrieval augmentation."}


class FtsParentTests(unittest.TestCase):
    """Corpora that store each parent inline in its chunks, with no paper_parents.json."""

    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.folder = Path(folder)
        self.chunks_path = self.folder / "paper_chunks.json"
        self.db = str(self.folder / "fts.db")
        # Keep the lookup away from any real data/paper_parents.json on this machine.
        self.enterContext(patch.object(query_rag, "PARENTS_PATH", str(self.folder / "paper_parents.json")))
        self.enterContext(patch.object(query_rag, "_parents_global", None))

    def write_chunks(self, chunks):
        self.chunks_path.write_text(json.dumps(chunks), encoding="utf-8")

    def parent_count(self):
        with closing(sqlite3.connect(self.db)) as con:
            return con.execute("SELECT COUNT(*) FROM parents").fetchone()[0]

    def test_keyword_hits_resolve_to_inline_parent_text(self):
        self.write_chunks([legacy_chunk(0), legacy_chunk(1), legacy_chunk(2, "2506.06962v3_p1", "Second page. " * 30)])
        self.assertTrue(build_index(str(self.chunks_path), self.db))
        self.assertEqual(self.parent_count(), 2)
        hit = query_rag.search_fts("autoregressive retrieval", db_path=self.db)[0][0]
        parent = query_rag.get_parent_contexts([hit["parent_id"]], db_path=self.db)[hit["parent_id"]]
        self.assertGreater(len(parent["text"]), len(hit["text"]))
        self.assertEqual((parent["paper_id"], parent["title"]), ("2506.06962v3", "AR-RAG"))

    def test_rerun_on_existing_index_adds_missing_parents_without_duplicating_chunks(self):
        self.write_chunks([legacy_chunk(0, parent_text=None), legacy_chunk(1, parent_text=None)])
        build_index(str(self.chunks_path), self.db)
        self.assertEqual(self.parent_count(), 0)
        self.write_chunks([legacy_chunk(0), legacy_chunk(1)])
        build_index(str(self.chunks_path), self.db)
        self.assertEqual(self.parent_count(), 1)
        with closing(sqlite3.connect(self.db)) as con:
            self.assertEqual(con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 2)

    def test_registry_parents_win_over_inline_copies(self):
        known = {"2506.06962v3_p0": {"text": "registry"}}
        self.assertEqual(parents_from_chunks([legacy_chunk(0)], known), {})
        self.assertEqual(parents_from_chunks([legacy_chunk(0, parent_text="")]), {})


if __name__ == "__main__":
    unittest.main()
