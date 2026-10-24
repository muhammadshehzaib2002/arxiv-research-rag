"""Share one local embedding model between retrieval and the answer cache."""
import threading

_local_embedding_function = None
_lock = threading.Lock()


def get_local_embedding_function():
    global _local_embedding_function
    with _lock:
        if _local_embedding_function is None:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
            _local_embedding_function = DefaultEmbeddingFunction()
    return _local_embedding_function
