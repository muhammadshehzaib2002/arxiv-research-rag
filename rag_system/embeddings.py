"""Share one local embedding model between retrieval and the answer cache."""
import os
import threading
from functools import cached_property

import numpy as np
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

_local_embedding_function = None
_lock = threading.Lock()


class _BatchPaddedMiniLM(ONNXMiniLM_L6_V2):
    """Chroma's all-MiniLM-L6-v2, padding each batch to its longest text instead of 256 tokens.

    Mean pooling ignores padding, so the vectors are identical to Chroma's; a short question
    no longer costs as much as a 256-token passage.
    """

    @cached_property
    def tokenizer(self):
        tokenizer = self.Tokenizer.from_file(
            os.path.join(self.DOWNLOAD_PATH, self.EXTRACTED_FOLDER_NAME, "tokenizer.json"))
        tokenizer.enable_truncation(max_length=256)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        return tokenizer

    def _forward(self, documents, batch_size=32):
        embeddings = []
        for start in range(0, len(documents), batch_size):
            encoded = self.tokenizer.encode_batch(list(documents[start:start + batch_size]))
            ids = np.array([e.ids for e in encoded], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            hidden = self.model.run(None, {"input_ids": ids, "attention_mask": mask,
                                           "token_type_ids": np.zeros_like(ids)})[0]
            weights = np.broadcast_to(np.expand_dims(mask, -1), hidden.shape)
            pooled = np.sum(hidden * weights, 1) / np.clip(weights.sum(1), a_min=1e-9, a_max=None)
            embeddings.append(self._normalize(pooled).astype(np.float32))
        return np.concatenate(embeddings)


class PersistentDefaultEmbeddingFunction(DefaultEmbeddingFunction):
    """Chroma's "default" embedding function, keeping one model loaded.

    Chroma's own DefaultEmbeddingFunction builds a new ONNX session on every call, which took
    about 0.9 s per question on the production CPU; this keeps the collection's "default" name.
    """

    def __init__(self):
        super().__init__()
        self._model = None
        self._model_lock = threading.Lock()

    def __call__(self, input):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    model = _BatchPaddedMiniLM()
                    model(["warm up"])  # Load the session and tokenizer once, before sharing.
                    self._model = model
        return self._model(input)


def get_local_embedding_function():
    global _local_embedding_function
    with _lock:
        if _local_embedding_function is None:
            _local_embedding_function = PersistentDefaultEmbeddingFunction()
    return _local_embedding_function
