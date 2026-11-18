import os
import unittest
from unittest.mock import patch

import numpy as np

from rag_system import embeddings
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

MODEL_FILE = os.path.join(ONNXMiniLM_L6_V2.DOWNLOAD_PATH, ONNXMiniLM_L6_V2.EXTRACTED_FOLDER_NAME, "model.onnx")


class PersistentEmbeddingTests(unittest.TestCase):
    def test_model_is_built_once_and_keeps_the_default_name(self):
        built = []
        class FakeModel:
            def __init__(self):
                built.append(self)
            def __call__(self, texts):
                return [[float(len(t))] for t in texts]
        with patch.object(embeddings, "_BatchPaddedMiniLM", FakeModel):
            function = embeddings.PersistentDefaultEmbeddingFunction()
            self.assertEqual(function(["ab"]), [[2.0]])
            self.assertEqual(function(["abc", "d"]), [[3.0], [1.0]])
        self.assertEqual(len(built), 1, "One model serves every call.")
        self.assertEqual(function.name(), "default", "Existing collections were saved with this name.")

    @unittest.skipUnless(os.path.exists(MODEL_FILE), "Chroma's MiniLM model is not downloaded here.")
    def test_batch_padding_gives_chromas_vectors(self):
        texts = ["short question", "a much longer passage about retrieval augmented generation " * 30, "x"]
        expected = np.array(ONNXMiniLM_L6_V2()(texts))
        got = np.array(embeddings.PersistentDefaultEmbeddingFunction()(texts))
        np.testing.assert_allclose(got, expected, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
