import os
import sys
import json
import time
import sqlite3
from pathlib import Path
from rag_system.utils import setup_windows_encoding, date_to_int
from rag_system.ingestion import staged_papers, load_chunk_records

setup_windows_encoding()

FTS_DB_PATH = os.path.join("data", "bm25_fts.db")
CHUNKS_JSON_PATH = os.path.join("data", "paper_chunks.json")
PARENTS_JSON_PATH = os.path.join("data", "paper_parents.json")



def init_fts_db(db_path=FTS_DB_PATH, rebuild=False):
    """
    Initializes the SQLite FTS5 database schema with WAL mode and synchronization triggers.
    """
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    if rebuild and os.path.exists(db_path):
        try:
            os.remove(db_path)
            print(f"🗑️ Removed existing database at {db_path} for rebuild.")
        except Exception as e:
            print(f"⚠️ Could not remove {db_path}: {e}")
        
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    
    # High-performance PRAGMAs for fast read/write and low overhead
    cur.execute("PRAGMA journal_mode = WAL;")
    cur.execute("PRAGMA synchronous = NORMAL;")
    cur.execute("PRAGMA temp_store = MEMORY;")
    cur.execute("PRAGMA cache_size = -64000;") # 64MB cache during build
    
    # Primary relational table for fast metadata lookup
    cur.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        chunk_id TEXT UNIQUE,
        paper_id TEXT,
        title TEXT,
        authors TEXT,
        published TEXT,
        published_int INTEGER,
        total_pages INTEGER,
        chunk_index INTEGER,
        word_count INTEGER,
        parent_id TEXT,
        pdf_url TEXT,
        text TEXT
    );
    """)
    
    cur.execute("""
    CREATE TABLE IF NOT EXISTS parents (
        parent_id TEXT PRIMARY KEY,
        paper_id TEXT,
        title TEXT,
        authors TEXT,
        published TEXT,
        published_int INTEGER,
        total_pages INTEGER,
        pdf_url TEXT,
        word_count INTEGER,
        text TEXT
    );
    """)

    cur.execute("CREATE INDEX IF NOT EXISTS idx_parents_paper_id ON parents(paper_id);")
    # Nullable columns preserve the distinction between legacy and known pages.
    for table in ("chunks", "parents"):
        columns = {row[1] for row in cur.execute(f"PRAGMA table_info({table})")}
        for name in ("page_start", "page_end", "extraction_version"):
            if name not in columns:
                cur.execute(f"ALTER TABLE {table} ADD COLUMN {name} INTEGER")
        if "extraction_warning" not in columns:
            cur.execute(f"ALTER TABLE {table} ADD COLUMN extraction_warning TEXT")

    
    # Index important metadata columns for instant SQL filtering
    cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_paper_id ON chunks(paper_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_pub_int ON chunks(published_int);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_pages ON chunks(total_pages);")
    
    # FTS5 Virtual Table for full-text BM25 search
    cur.execute("""
    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        title,
        text,
        content='chunks',
        content_rowid='id',
        tokenize='unicode61'
    );
    """)
    
    # Synchronization triggers to ensure the inverted index is always up-to-date
    cur.execute("""
    CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
        INSERT INTO chunks_fts(rowid, title, text) VALUES (new.id, new.title, new.text);
    END;
    """)
    cur.execute("""
    CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
        INSERT INTO chunks_fts(chunks_fts, rowid, title, text) VALUES('delete', old.id, old.title, old.text);
    END;
    """)
    cur.execute("""
    CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
        INSERT INTO chunks_fts(chunks_fts, rowid, title, text) VALUES('delete', old.id, old.title, old.text);
        INSERT INTO chunks_fts(rowid, title, text) VALUES (new.id, new.title, new.text);
    END;
    """)
    
    con.commit()
    return con


def sync_paper_fts(chunks, parents, db_path=FTS_DB_PATH):
    """Replace one paper's children and parents, including both FTS triggers."""
    con = init_fts_db(db_path)
    try:
        with con:
            paper_ids = {c["paper_id"] for c in chunks} | {p["paper_id"] for p in parents.values()}
            for paper_id in paper_ids:
                con.execute("DELETE FROM chunks WHERE paper_id=?", (paper_id,))
                con.execute("DELETE FROM parents WHERE paper_id=?", (paper_id,))
            for c in chunks:
                authors = c.get("authors", [])
                authors = ", ".join(authors) if isinstance(authors, list) else authors
                con.execute("""INSERT INTO chunks (chunk_id,paper_id,title,authors,published,published_int,
                    total_pages,chunk_index,word_count,parent_id,pdf_url,text,page_start,page_end,extraction_version,extraction_warning)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (c["chunk_id"], c["paper_id"], c.get("title", ""), authors, c.get("published", ""),
                     c.get("published_int", 0), c.get("total_pages", 0), c["chunk_index"], c["word_count"],
                     c["parent_id"], c.get("pdf_url", ""), c["text"], c.get("page_start"), c.get("page_end"),
                     c.get("extraction_version"), c.get("extraction_warning")))
            for p in parents.values():
                authors = p.get("authors", [])
                authors = ", ".join(authors) if isinstance(authors, list) else authors
                con.execute("""INSERT INTO parents (parent_id,paper_id,title,authors,published,published_int,
                    total_pages,pdf_url,word_count,text,page_start,page_end,extraction_version,extraction_warning)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (p["parent_id"],p["paper_id"],p.get("title", ""),authors,p.get("published", ""),
                     p.get("published_int", 0),p.get("total_pages", 0),p.get("pdf_url", ""),p["word_count"],p["text"],
                     p.get("page_start"),p.get("page_end"),p.get("extraction_version"),p.get("extraction_warning")))
    finally:
        con.close()


def build_parent_lookup(parents_path=PARENTS_JSON_PATH):
    """
    Loads paper_parents.json and returns the raw dict:
        { parent_id: { "text": "...", "title": "...", "authors": [...], ... }, ... }
    Returns {} if the file is missing.
    """
    if not os.path.exists(parents_path):
        print(f"⚠️ Parents file not found at {parents_path}. Parent data will be empty.")
        return {}
    with open(parents_path, "r", encoding="utf-8") as f:
        return json.load(f)


def parents_from_chunks(chunks, known=()):
    """Parents for chunks that carry their parent's text inline (`parent_text`).

    Older corpora stored each parent inside its children instead of in paper_parents.json;
    without this, keyword-search results could not be expanded to their parent passage.
    Parents already in `known` are left alone.
    """
    parents = {}
    for c in chunks:
        pid, text = c.get("parent_id"), c.get("parent_text")
        if not pid or not text or pid in known or pid in parents:
            continue
        parents[pid] = {
            "paper_id": c.get("paper_id", ""), "title": c.get("title", ""), "authors": c.get("authors", ""),
            "published": c.get("published", ""),
            "published_int": c.get("published_int") or date_to_int(c.get("published", "")),
            "total_pages": c.get("total_pages", 0), "pdf_url": c.get("pdf_url", ""),
            "word_count": len(text.split()), "text": text,
        }
    return parents

def build_index(chunks_path=CHUNKS_JSON_PATH, db_path=FTS_DB_PATH, rebuild=False):
    """
    Reads paper chunks and populates the SQLite FTS5 database in bulk.
    """
    if not os.path.exists(chunks_path) and not any(staged_papers(Path(chunks_path).parent)):
        print(f"❌ Chunks file not found at {chunks_path}!")
        return False
        
    print(f"🚀 Initializing SQLite FTS5 index build at: {db_path}")
    start_time = time.time()
    
    con = init_fts_db(db_path=db_path, rebuild=rebuild)
    cur = con.cursor()
    
    # Check how many chunks already exist in the database
    cur.execute("SELECT COUNT(*) FROM chunks;")
    existing_count = cur.fetchone()[0]
    print(f"📦 Currently indexed in SQLite: {existing_count} chunks.")
    
    print(f"📖 Loading chunks from {chunks_path}...")
    load_start = time.time()
    chunks = load_chunk_records(chunks_path)
    print(f"✅ Loaded {len(chunks)} chunks into memory in {time.time() - load_start:.2f}s.")

    print(f"📖 Loading parent registry from {PARENTS_JSON_PATH}...")
    parent_lookup = build_parent_lookup(str(Path(chunks_path).parent / "paper_parents.json"))
    print(f"✅ Loaded {len(parent_lookup):,} parent entries.")
    inline_parents = parents_from_chunks(chunks, parent_lookup)
    if inline_parents:
        print(f"✅ Recovered {len(inline_parents):,} more parents from the chunks' inline parent text.")
        parent_lookup.update(inline_parents)

    # Filter for new chunks if not rebuilding
    if not rebuild and existing_count > 0:
        cur.execute("SELECT chunk_id FROM chunks;")
        existing_ids = set(row[0] for row in cur.fetchall())
        chunks_to_insert = [c for c in chunks if c.get("chunk_id") not in existing_ids]
    else:
        chunks_to_insert = chunks
        
    total_to_insert = len(chunks_to_insert)
    print(f"📥 Inserting {total_to_insert} chunks into SQLite FTS5...")
    
    batch_size = 5000
    insert_sql = """
    INSERT OR IGNORE INTO chunks (
        chunk_id, paper_id, title, authors, published, published_int,
        total_pages, chunk_index, word_count, parent_id, pdf_url, text
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    
    insert_start = time.time()
    for i in range(0, total_to_insert, batch_size):
        batch = chunks_to_insert[i : i + batch_size]
        rows = []
        for c in batch:
            authors_str = ", ".join(c["authors"]) if isinstance(c.get("authors"), list) else str(c.get("authors", ""))
            pub_str = c.get("published", "")
            pub_int = c.get("published_int") or date_to_int(pub_str)
            
            rows.append((
                c.get("chunk_id", ""),
                c.get("paper_id", ""),
                c.get("title", ""),
                authors_str,
                pub_str,
                pub_int,
                int(c.get("total_pages", 0)),
                int(c.get("chunk_index", 0)),
                int(c.get("word_count", 0)),
                c.get("parent_id", ""),
                c.get("pdf_url", ""),
                c.get("text", "")
            ))
            
        cur.executemany(insert_sql, rows)
        con.commit()
        done = min(i + batch_size, total_to_insert)
        print(f"   Indexed [{done}/{total_to_insert}] chunks ({done / total_to_insert * 100:.1f}%)...")

    print(f"📥 Inserting {len(parent_lookup)} parents into SQLite...")
    parent_insert_sql = """
    INSERT OR IGNORE INTO parents (
        parent_id, paper_id, title, authors, published, published_int,
        total_pages, pdf_url, word_count, text
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    parent_rows = []
    for pid, p in parent_lookup.items():
        authors_str = ", ".join(p["authors"]) if isinstance(p.get("authors"), list) else str(p.get("authors", ""))
        parent_rows.append((
            pid,
            p.get("paper_id", ""),
            p.get("title", ""),
            authors_str,
            p.get("published", ""),
            p.get("published_int", 0),
            int(p.get("total_pages", 0)),
            p.get("pdf_url", ""),
            int(p.get("word_count", 0)),
            p.get("text", ""),
        ))
    cur.executemany(parent_insert_sql, parent_rows)
    con.commit()
    print(f"   ✅ Inserted {len(parent_rows)} parents.")
    # ⬆️ END PARENTS BLOCK ⬆️

    # Staged replacements carry page metadata and replace obsolete child IDs.
    con.close()
    for record in staged_papers(Path(chunks_path).parent):
        sync_paper_fts(record["children"], record["parents"], db_path)
    con = sqlite3.connect(db_path)
    cur = con.cursor()

    # Optimize FTS index structure
    print("⚡ Optimizing FTS5 inverted index (merging b-tree segments)...")
    cur.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize');")
    con.commit()
    
    cur.execute("SELECT COUNT(*) FROM chunks;")
    final_count = cur.fetchone()[0]
    con.close()
    
    total_elapsed = time.time() - start_time
    file_size_mb = os.path.getsize(db_path) / (1024 * 1024)
    print(f"\n🎉 SQLite FTS5 Indexing Complete!")
    print(f"📊 Total Chunks Indexed: {final_count}")
    print(f"💾 Database File Size:   {file_size_mb:.1f} MB (at {db_path})")
    print(f"⏱️ Total Elapsed Time:   {total_elapsed:.2f}s")
    return True

if __name__ == "__main__":
    rebuild_flag = "--rebuild" in sys.argv
    build_index(rebuild=rebuild_flag)
