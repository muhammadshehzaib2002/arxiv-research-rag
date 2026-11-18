"""User accounts, sign-in sessions and saved conversations in a small SQLite database.

Using the site needs no account; signing in only adds saved chat history.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

SESSION_COOKIE = "rag_session"
SESSION_SECONDS = 30 * 24 * 3600
MAX_CONVERSATIONS_PER_USER = 1000
MAX_MESSAGES_PER_CONVERSATION = 400
DEFAULT_RETENTION_DAYS = 180
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2 ** 14, 8, 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_by_user ON sessions(user_id);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS conversations_by_user ON conversations(user_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    sources TEXT,
    verification TEXT,
    deep_research INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation_id, id);
"""

_ready = set()
_ready_lock = threading.Lock()
_dummy_hash = None


class AccountError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


def database_path():
    configured = os.getenv("RAG_APP_DB")
    return Path(configured) if configured else Path(os.getenv("RAG_DATA_DIR", "data")) / "app.db"


@contextmanager
def _connect():
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        key = str(path.resolve())
        if key not in _ready:
            with _ready_lock:
                if key not in _ready:
                    connection.execute("PRAGMA journal_mode = WAL")
                    connection.executescript(_SCHEMA)
                    _ready.add(key)
        with connection:
            yield connection
    finally:
        connection.close()


# ---------------------------------------------------------------- passwords

def hash_password(password):
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password, stored):
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p),
                                   dklen=len(digest) // 2, maxmem=64 * 1024 * 1024)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate.hex(), digest)


def normalize_email(email):
    email = (email or "").strip().lower()
    if len(email) > 254 or not EMAIL_PATTERN.match(email):
        raise AccountError(422, "Enter a valid email address.")
    return email


def _public_user(row):
    return {"id": row["id"], "email": row["email"]}


# ---------------------------------------------------------------- accounts and sessions

def register(email, password):
    email = normalize_email(email)
    password_hash = hash_password(password)
    with _connect() as db:
        try:
            cursor = db.execute("INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                                (email, password_hash, time.time()))
        except sqlite3.IntegrityError:
            raise AccountError(409, "An account with this email already exists. Sign in instead.") from None
        return {"id": cursor.lastrowid, "email": email}


def authenticate(email, password):
    """Return the user for valid credentials, else None. Unknown emails cost the same time as wrong passwords."""
    global _dummy_hash
    try:
        email = normalize_email(email)
    except AccountError:
        return None
    with _connect() as db:
        row = db.execute("SELECT id, email, password_hash FROM users WHERE email = ?", (email,)).fetchone()
    if row is None:
        _dummy_hash = _dummy_hash or hash_password(secrets.token_hex(16))
        verify_password(password, _dummy_hash)
        return None
    return _public_user(row) if verify_password(password, row["password_hash"]) else None


def _token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user_id):
    token = secrets.token_urlsafe(32)
    now = time.time()
    with _connect() as db:
        db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        db.execute("INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                   (_token_hash(token), user_id, now + SESSION_SECONDS))
    return token


def session_user(token):
    if not token or len(token) > 200:
        return None
    with _connect() as db:
        row = db.execute(
            "SELECT users.id, users.email FROM sessions JOIN users ON users.id = sessions.user_id "
            "WHERE sessions.token_hash = ? AND sessions.expires_at > ?", (_token_hash(token), time.time())).fetchone()
    return _public_user(row) if row else None


def delete_session(token):
    if token:
        with _connect() as db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))


def delete_account(user_id, password):
    """Erase the user and, by cascade, their sessions, chats and messages.
    Returns False (and deletes nothing) when the password is wrong."""
    with _connect() as db:
        row = db.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None or not verify_password(password, row["password_hash"]):
        return False
    with _connect() as db:
        # Overwrite the deleted rows instead of leaving them readable in free database pages.
        db.execute("PRAGMA secure_delete = ON")
        db.execute("DELETE FROM users WHERE id = ?", (user_id,))
    return True


def retention_days():
    """Days a saved chat is kept after its last message; 0 keeps chats until the user deletes them."""
    try:
        return max(0, int(os.getenv("RAG_CHAT_RETENTION_DAYS", str(DEFAULT_RETENTION_DAYS))))
    except ValueError:
        return DEFAULT_RETENTION_DAYS


def purge_expired(now=None):
    """Apply the retention policy: delete expired sign-in sessions and chats with no activity
    for longer than `retention_days()`. Returns how many of each were removed."""
    now = time.time() if now is None else now
    days = retention_days()
    with _connect() as db:
        db.execute("PRAGMA secure_delete = ON")
        sessions = db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,)).rowcount
        conversations = (db.execute("DELETE FROM conversations WHERE updated_at < ?",
                                    (now - days * 86400,)).rowcount if days else 0)
    return {"sessions": sessions, "conversations": conversations}


def export_account(user_id):
    """Everything stored about the user, as JSON-ready data (the password hash is left out)."""
    with _connect() as db:
        user = db.execute("SELECT id, email, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
        if user is None:
            return None
        ids = [row["id"] for row in db.execute(
            "SELECT id FROM conversations WHERE user_id = ? ORDER BY created_at", (user_id,))]
    return {
        "exported_at": time.time(),
        "account": {"id": user["id"], "email": user["email"], "created_at": user["created_at"]},
        "conversations": [conversation for conversation in (get_conversation(user_id, cid) for cid in ids)
                          if conversation is not None],
    }


# ---------------------------------------------------------------- conversations

def _summary(row):
    return {"id": row["id"], "title": row["title"], "created_at": row["created_at"], "updated_at": row["updated_at"]}


def list_conversations(user_id, limit=200):
    with _connect() as db:
        rows = db.execute("SELECT id, title, created_at, updated_at FROM conversations WHERE user_id = ? "
                          "ORDER BY updated_at DESC LIMIT ?", (user_id, limit)).fetchall()
    return [_summary(row) for row in rows]


def create_conversation(user_id, title):
    now = time.time()
    conversation_id = uuid.uuid4().hex
    with _connect() as db:
        count = db.execute("SELECT COUNT(*) FROM conversations WHERE user_id = ?", (user_id,)).fetchone()[0]
        if count >= MAX_CONVERSATIONS_PER_USER:
            raise AccountError(409, "You have reached the limit of saved chats. Delete some old chats to save new ones.")
        db.execute("INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                   (conversation_id, user_id, title, now, now))
    return {"id": conversation_id, "title": title, "created_at": now, "updated_at": now}


def get_conversation(user_id, conversation_id):
    with _connect() as db:
        row = db.execute("SELECT id, title, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
                         (conversation_id, user_id)).fetchone()
        if row is None:
            return None
        messages = db.execute("SELECT role, content, sources, verification, deep_research, created_at FROM messages "
                              "WHERE conversation_id = ? ORDER BY id", (conversation_id,)).fetchall()
    conversation = _summary(row)
    conversation["messages"] = [{
        "role": message["role"],
        "content": message["content"],
        "sources": json.loads(message["sources"]) if message["sources"] else [],
        "verification": json.loads(message["verification"]) if message["verification"] else None,
        "deep_research": bool(message["deep_research"]),
        "created_at": message["created_at"],
    } for message in messages]
    return conversation


def rename_conversation(user_id, conversation_id, title):
    with _connect() as db:
        cursor = db.execute("UPDATE conversations SET title = ? WHERE id = ? AND user_id = ?",
                            (title, conversation_id, user_id))
    return cursor.rowcount == 1


def delete_conversation(user_id, conversation_id):
    with _connect() as db:
        cursor = db.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id))
    return cursor.rowcount == 1


def add_turn(user_id, conversation_id, question, answer, sources, verification, deep_research):
    """Append one question and its answer. Returns False when the conversation is not the user's."""
    now = time.time()
    with _connect() as db:
        owned = db.execute("SELECT 1 FROM conversations WHERE id = ? AND user_id = ?",
                           (conversation_id, user_id)).fetchone()
        if owned is None:
            return False
        count = db.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (conversation_id,)).fetchone()[0]
        if count + 2 > MAX_MESSAGES_PER_CONVERSATION:
            raise AccountError(409, "This chat is too long to save more messages. Start a new chat.")
        db.executemany(
            "INSERT INTO messages (conversation_id, role, content, sources, verification, deep_research, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)", [
                (conversation_id, "user", question, None, None, int(deep_research), now),
                (conversation_id, "assistant", answer, json.dumps(sources, ensure_ascii=False),
                 json.dumps(verification, ensure_ascii=False) if verification is not None else None,
                 int(deep_research), now),
            ])
        db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
    return True
