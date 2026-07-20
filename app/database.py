import json
import sqlite3
import threading
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "chatbot.db"

_lock = threading.Lock()


def _connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _lock, _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT NOT NULL,
                name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                chunk_count INTEGER NOT NULL DEFAULT 0,
                error_message TEXT,
                ingested_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding TEXT NOT NULL,
                FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


def create_source(url: str, name: str) -> int:
    with _lock, _connect() as conn:
        cur = conn.execute(
            "INSERT INTO sources (url, name, status) VALUES (?, ?, 'pending')",
            (url, name),
        )
        conn.commit()
        return cur.lastrowid


def update_source_status(source_id: int, status: str, chunk_count: int = None, error_message: str = None):
    with _lock, _connect() as conn:
        fields = ["status = ?"]
        values = [status]
        if chunk_count is not None:
            fields.append("chunk_count = ?")
            values.append(chunk_count)
        if error_message is not None:
            fields.append("error_message = ?")
            values.append(error_message)
        values.append(source_id)
        conn.execute(f"UPDATE sources SET {', '.join(fields)} WHERE id = ?", values)
        conn.commit()


def list_sources():
    with _lock, _connect() as conn:
        rows = conn.execute("SELECT * FROM sources ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def get_source(source_id: int):
    with _lock, _connect() as conn:
        row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
        return dict(row) if row else None


def delete_source(source_id: int):
    with _lock, _connect() as conn:
        conn.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))
        conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))
        conn.commit()


def add_chunks(source_id: int, chunks: list[tuple[int, str, list[float]]]):
    with _lock, _connect() as conn:
        conn.executemany(
            "INSERT INTO chunks (source_id, page_number, text, embedding) VALUES (?, ?, ?, ?)",
            [(source_id, page, text, json.dumps(embedding)) for page, text, embedding in chunks],
        )
        conn.commit()


def all_chunks_with_source():
    with _lock, _connect() as conn:
        rows = conn.execute(
            """
            SELECT chunks.id, chunks.page_number, chunks.text, chunks.embedding,
                   sources.name AS source_name, sources.status
            FROM chunks
            JOIN sources ON sources.id = chunks.source_id
            WHERE sources.status = 'ready'
            """
        ).fetchall()
        results = []
        for r in rows:
            row = dict(r)
            row["embedding"] = json.loads(row["embedding"])
            results.append(row)
        return results
