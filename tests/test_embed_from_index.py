import json
import tempfile
import unittest
from pathlib import Path

import chromadb

from scripts import populate_db
from scripts.build_fts_index import sync_paper_fts


def chunk(paper, index):
    return {"chunk_id": f"{paper}_c{index}", "paper_id": paper, "title": f"Title {paper}", "authors": ["A"],
            "published": "2025-01-02", "published_int": 20250102, "total_pages": 9, "chunk_index": index,
            "word_count": 5, "parent_id": f"{paper}_p0", "pdf_url": "", "text": f"text {paper} {index}"}


def fake_embed(texts):
    return [[float(len(t)), 1.0, 0.5] for t in texts]


class EmbedFromIndexTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db, self.live_path, self.staging_path = str(folder / "fts.db"), str(folder / "live"), str(folder / "stage")
        sync_paper_fts([chunk("kept", i) for i in range(3)] + [chunk("junk", 0)] + [chunk("old", 0)], {}, self.db)
        live = chromadb.PersistentClient(path=self.live_path).get_or_create_collection(
            populate_db.COLLECTION_NAME, embedding_function=None)
        live.upsert(ids=["old_c0"], embeddings=fake_embed(["x"]), documents=["x"], metadatas=[{"paper_id": "old"}])
        self.folder = folder

    def run_embed(self, skip=()):
        return populate_db.embed_missing_from_index(skip, db_path=self.db, chroma_path=self.live_path,
                                                    staging_path=self.staging_path, embed=fake_embed, batch_size=2)

    def test_stages_only_missing_chunks_skips_listed_papers_and_resumes(self):
        self.assertEqual(self.run_embed({"junk"}), 3)
        self.assertEqual(self.run_embed({"junk"}), 0, "A rerun resumes instead of embedding again.")
        live = chromadb.PersistentClient(path=self.live_path).get_collection(populate_db.COLLECTION_NAME)
        self.assertEqual(live.count(), 1, "The live collection is not written while staging.")
        self.assertEqual(populate_db.merge_staging(self.live_path, self.staging_path, batch_size=2), 3)
        got = live.get(ids=["kept_c1"], include=["metadatas", "embeddings"])
        self.assertEqual(got["metadatas"][0]["parent_id"], "kept_p0")
        self.assertEqual(list(got["embeddings"][0]), fake_embed(["text kept 1"])[0])
        self.assertFalse(live.get(ids=["junk_c0"])["ids"])

    def test_skip_list_reads_offtopic_report_or_plain_ids(self):
        report = self.folder / "report.json"
        report.write_text(json.dumps({"papers": [{"paper_id": "a", "off_topic": True},
                                                 {"paper_id": "b", "off_topic": False}]}), encoding="utf-8")
        plain = self.folder / "ids.txt"
        plain.write_text("# reviewed\nc\n\nd\n", encoding="utf-8")
        self.assertEqual(populate_db.load_skip_list(str(report)), {"a"})
        self.assertEqual(populate_db.load_skip_list(str(plain)), {"c", "d"})
        self.assertEqual(populate_db.load_skip_list(None), set())


if __name__ == "__main__":
    unittest.main()
