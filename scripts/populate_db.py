import os
import json
import time
import sys
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv
from rag_system.utils import setup_windows_encoding, date_to_int
from rag_system.ingestion import chunk_metadata, load_chunk_records

setup_windows_encoding()

# Load environment variables
load_dotenv()

# Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "gemini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
CHROMA_PATH = os.getenv("CHROMA_PATH", "data/chroma_db")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "arxiv_papers") # Defaulting or using env collection name

def init_gemini():
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
        raise ValueError(
            "❌ GEMINI_API_KEY is not set or is still the default placeholder in your .env file.\n"
            "Please add your actual Gemini API key to .env before running this script."
        )
    genai.configure(api_key=GEMINI_API_KEY)

def load_chunks():
    chunks_path = os.path.join("data", "paper_chunks.json")
    chunks = load_chunk_records(chunks_path)
    if not chunks:
        raise FileNotFoundError("No chunk records found; run the PDF chunker first.")
    return chunks


def embed_texts(texts, model=EMBEDDING_MODEL):
    """
    Generates embeddings for a list of texts using the Gemini API.
    Includes retry logic with exponential backoff for rate limits.
    """
    max_retries = 5
    backoff_factor = 2
    delay = 5  # Start with a 5-second delay
    
    for attempt in range(max_retries):
        try:
            response = genai.embed_content(
                model=model,
                content=texts,
                task_type="retrieval_document"
            )
            return response['embedding']
        except Exception as e:
            err_msg = str(e).lower()
            if "429" in err_msg or "quota" in err_msg or "resource_exhausted" in err_msg or "limit" in err_msg:
                if attempt < max_retries - 1:
                    print(f"   ⚠️ Rate limit hit (429/Quota). Retrying in {delay} seconds (Attempt {attempt + 1}/{max_retries})...")
                    time.sleep(delay)
                    delay *= backoff_factor
                    continue
            print(f"❌ Error generating embeddings: {e}")
            raise e


def populate_database(rebuild=False, refresh=False):
    print("🚀 Initializing RAG Database Population...")
    
    # 1. Initialize Gemini
    if EMBEDDING_PROVIDER == "gemini":
        init_gemini()
    
    # 2. Load Chunks
    chunks = load_chunks()
    total_chunks = len(chunks)
    print(f"📚 Loaded {total_chunks} text chunks from paper_chunks.json")

    # 3. Setup Chroma Client
    print(f"📁 Connecting to Chroma DB at: {CHROMA_PATH}")
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    
    if rebuild:
        try:
            print(f"🗑️ Rebuild flag active. Deleting collection '{COLLECTION_NAME}'...")
            chroma_client.delete_collection(COLLECTION_NAME)
            print("   ✅ Collection deleted successfully.")
        except Exception as delete_err:
            print(f"   ⚠️ Could not delete collection (it might not exist yet): {delete_err}")
    
    
    # Get or create collection
    if EMBEDDING_PROVIDER == "local":
        from chromadb.utils import embedding_functions
        ef = embedding_functions.DefaultEmbeddingFunction()
        print("🤖 Using local ONNX MiniLM embedding function.")
    else:
        ef = None
        print("🌐 Using Gemini API embedding function.")
        
    try:
        print(f"📦 Creating/getting collection '{COLLECTION_NAME}'...")
        collection = chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
            metadata={"description": "arXiv Research Papers Chunks"}
        )
        print("   ✅ Collection loaded successfully.")
    except Exception as e:
        import traceback
        with open("populate_error.txt", "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        print(f"❌ Error getting/creating collection: {e}")
        raise e
    
    # Retrieve existing IDs from collection to avoid duplicate processing
    try:
        existing_ids = set(collection.get(include=[])["ids"])
        print(f"🔍 Found {len(existing_ids)} existing chunks already indexed in database.")
    except Exception as get_err:
        print(f"⚠️ Could not fetch existing IDs from database (might be empty): {get_err}")
        existing_ids = set()

    # Filter to only keep chunks not already in the vector database
    new_chunks = [c for c in chunks if refresh or c["chunk_id"] not in existing_ids]
    total_new_chunks = len(new_chunks)
    print(f"📦 Populating collection '{COLLECTION_NAME}' with {total_new_chunks} new chunks...")

    # 4. Generate Embeddings and Upsert in Batches
    batch_size = 1000 if EMBEDDING_PROVIDER == "local" else 10
    start_time = time.time()
    
    for i in range(0, total_new_chunks, batch_size):
        batch = new_chunks[i : i + batch_size]
        
        # Prepare data for Chroma
        ids = [chunk["chunk_id"] for chunk in batch]
        documents = [chunk["text"] for chunk in batch]
        
        metadatas = [chunk_metadata(chunk) for chunk in batch]

        print(f"📥 Processing batch {i // batch_size + 1}/{(total_chunks + batch_size - 1) // batch_size} ({len(batch)} chunks)...")
        
        # Generate embeddings and Upsert into Chroma
        try:
            if EMBEDDING_PROVIDER == "gemini":
                embeddings = embed_texts(documents)
                collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=documents,
                    metadatas=metadatas
                )
            else:
                # Local provider: let Chroma compute embeddings automatically
                collection.upsert(
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas
                )
            print(f"   ✅ Stored batch successfully.")
        except Exception as e:
            print(f"   ⚠️ Failed to process batch starting at index {i}. Error: {e}")
            raise RuntimeError(f"Vector ingestion failed at batch offset {i}; keyword sync was not run.") from e
        
        # Avoid hitting API rate limits too quickly if using Gemini
        if EMBEDDING_PROVIDER == "gemini":
            time.sleep(2)


    if refresh:
        obsolete = existing_ids - {chunk["chunk_id"] for chunk in chunks}
        if obsolete:
            collection.delete(ids=list(obsolete))

    # Sync SQLite FTS5 inverted index with any new chunks
    from scripts.build_fts_index import build_index
    print("\n🔄 Synchronizing SQLite FTS5 BM25 index...")
    if not build_index():
        raise RuntimeError("Keyword-index synchronization failed; ingestion is incomplete. Rerun population to retry.")

    duration = time.time() - start_time
    print(f"\n🎉 Database population and keyword synchronization complete in {duration:.2f} seconds!")
    print(f"👉 Total items stored in '{COLLECTION_NAME}': {collection.count()}")

FTS_DB_PATH = os.path.join("data", "bm25_fts.db")
STAGING_PATH = os.getenv("CHROMA_STAGING_PATH", os.path.join("data", "chroma_staging"))
FTS_COLUMNS = ("chunk_id", "paper_id", "title", "authors", "published", "published_int", "total_pages",
               "chunk_index", "word_count", "parent_id", "pdf_url", "text", "page_start", "page_end",
               "extraction_version", "extraction_warning")


def load_skip_list(path):
    """Paper IDs to leave out: a find_offtopic_papers JSON report (its off-topic papers) or one ID per line."""
    if not path:
        return set()
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    try:
        report = json.loads(text)
    except ValueError:
        return {line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")}
    return {row["paper_id"] for row in report.get("papers", []) if row.get("off_topic")}


def iter_index_chunks(db_path=FTS_DB_PATH, batch_size=1000):
    """Stream chunk rows from the keyword index a batch at a time instead of loading the multi-GB JSON."""
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as con:
        cursor = con.execute(f"SELECT {', '.join(FTS_COLUMNS)} FROM chunks ORDER BY id")
        while rows := cursor.fetchmany(batch_size):
            yield from (dict(zip(FTS_COLUMNS, row)) for row in rows)


def local_embedder():
    from chromadb.utils import embedding_functions
    ef = embedding_functions.DefaultEmbeddingFunction()
    return lambda texts: [list(map(float, vector)) for vector in ef(texts)]


def embed_missing_from_index(skip_papers=(), db_path=FTS_DB_PATH, chroma_path=CHROMA_PATH,
                             staging_path=STAGING_PATH, embed=None, batch_size=1000):
    """Embed chunks that are in the keyword index but not in the live Chroma collection.

    Vectors go to a separate staging database so the live collection, which the running app
    holds in memory and writes to, is never written by a second process. Each batch is saved
    as it finishes; rerunning skips everything already in the live or staging collection.
    Merge into the live collection afterwards with --merge-staging while the app is stopped.
    """
    if EMBEDDING_PROVIDER != "local" and embed is None:
        raise ValueError("--from-keyword-index embeds with the local model; set EMBEDDING_PROVIDER=local.")
    embed = embed or local_embedder()
    skip = set(skip_papers)
    live = chromadb.PersistentClient(path=chroma_path).get_collection(COLLECTION_NAME, embedding_function=None)
    staging = chromadb.PersistentClient(path=staging_path).get_or_create_collection(
        COLLECTION_NAME, embedding_function=None, metadata={"description": "Staged vectors awaiting merge"})
    done = set(live.get(include=[])["ids"]) | set(staging.get(include=[])["ids"])
    print(f"🔍 {len(done):,} chunks already embedded (live + staging); skipping {len(skip):,} papers.", flush=True)

    stored = skipped = 0
    started = time.time()
    batch = []

    def flush_batch():
        nonlocal stored
        documents = [c["text"] for c in batch]
        staging.upsert(ids=[c["chunk_id"] for c in batch], embeddings=embed(documents),
                       documents=documents, metadatas=[chunk_metadata(c) for c in batch])
        stored += len(batch)
        rate = stored / max(time.time() - started, 1e-9)
        print(f"   ✅ Staged {stored:,} chunks ({rate:.1f}/s).", flush=True)
        batch.clear()

    for chunk in iter_index_chunks(db_path):
        if chunk["chunk_id"] in done:
            continue
        if chunk["paper_id"] in skip:
            skipped += 1
            continue
        batch.append(chunk)
        if len(batch) == batch_size:
            flush_batch()
    if batch:
        flush_batch()
    print(f"🎉 Staged {stored:,} new chunks in {time.time() - started:.0f}s; skipped {skipped:,} chunks "
          f"from listed papers. Staging now holds {staging.count():,}. Run --merge-staging with the app stopped.",
          flush=True)
    return stored


def merge_staging(chroma_path=CHROMA_PATH, staging_path=STAGING_PATH, batch_size=1000):
    """Copy staged vectors into the live collection without re-embedding. Run while the app is stopped."""
    live = chromadb.PersistentClient(path=chroma_path).get_collection(COLLECTION_NAME, embedding_function=None)
    staging = chromadb.PersistentClient(path=staging_path).get_collection(COLLECTION_NAME, embedding_function=None)
    total, before = staging.count(), live.count()
    for offset in range(0, total, batch_size):
        got = staging.get(limit=batch_size, offset=offset, include=["embeddings", "documents", "metadatas"])
        live.upsert(ids=got["ids"], embeddings=got["embeddings"], documents=got["documents"],
                    metadatas=got["metadatas"])
        print(f"   ✅ Merged {min(offset + batch_size, total):,}/{total:,}", flush=True)
    print(f"🎉 Live collection: {before:,} -> {live.count():,} chunks. The staging folder can now be deleted.",
          flush=True)
    return live.count() - before


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Populate the Chroma Vector Database.")
    parser.add_argument("--rebuild", action="store_true", help="Delete and recreate the Chroma collection.")
    parser.add_argument("--refresh", action="store_true", help="Re-embed and update all canonical chunks, including page provenance.")
    parser.add_argument("--from-keyword-index", action="store_true",
                        help="Embed chunks missing from Chroma, streaming them from the keyword index into a "
                             "staging database (low memory; safe while the app runs).")
    parser.add_argument("--skip-papers", help="With --from-keyword-index: a find_offtopic_papers JSON report or "
                                              "a file with one paper ID per line to leave out.")
    parser.add_argument("--merge-staging", action="store_true",
                        help="Copy staged vectors into the live collection. Stop the app first.")
    args = parser.parse_args()

    try:
        if args.merge_staging:
            merge_staging()
        elif args.from_keyword_index:
            embed_missing_from_index(load_skip_list(args.skip_papers))
        else:
            populate_database(rebuild=args.rebuild, refresh=args.refresh)
    except Exception as err:
        print(err)
        sys.exit(1)
