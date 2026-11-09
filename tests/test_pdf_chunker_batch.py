import json
import os
import tempfile
import unittest
from unittest.mock import patch

from rag_system import pdf_extraction
from scripts import pdf_chunker


class PdfChunkerBatchTests(unittest.TestCase):
    def test_every_downloaded_paper_is_chunked_not_just_the_first(self):
        papers = [{"paper_id": f"2401.0000{i}", "title": f"Paper {i}", "authors": ["A"],
                   "published": "2024-01-01", "pdf_url": ""} for i in (1, 2, 3)]
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "data", "papers"))
            for paper in papers:
                open(os.path.join(root, "data", "papers", f"{paper['paper_id']}_{paper['title']}.pdf"), "wb").close()
            with open(os.path.join(root, "data", "papers_metadata.json"), "w", encoding="utf-8") as f:
                json.dump(papers, f)
            pages = [{"page": 1, "text": "Retrieval augmented generation evaluation words"}]
            try:
                os.chdir(root)
                with patch.object(pdf_extraction, "extract_pdf", return_value=pages), \
                        patch.object(pdf_chunker, "build_paper_chunks", return_value=([{"chunk_id": "c"}], {"p": {}})), \
                        patch.object(pdf_chunker, "persist_paper_records") as persist:
                    pdf_chunker.main()
            finally:
                os.chdir(previous)
        self.assertEqual([call.args[0]["paper_id"] for call in persist.call_args_list],
                         [p["paper_id"] for p in papers])


if __name__ == "__main__":
    unittest.main()
