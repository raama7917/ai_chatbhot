import json

from databases.connection import get_connection

# Words that suggest a follow-up, whose meaning depends on the chat
FOLLOW_UP_WORDS = {"it", "that", "this", "these", "those", "them", "more", "again", "above"}


def _normalize(question):
    return " ".join(question.lower().split()).rstrip("?.! ")


def is_cacheable(question):
    return not FOLLOW_UP_WORDS & set(_normalize(question).split())


def _connect():
    connection = get_connection()
    connection.execute("""
        CREATE TABLE IF NOT EXISTS answer_cache (
            question TEXT,
            version TEXT,
            answer TEXT,
            sources TEXT,
            PRIMARY KEY (question, version)
        )
    """)
    return connection


def get_cached(question, version):
    connection = _connect()
    row = connection.execute(
        "SELECT answer, sources FROM answer_cache WHERE question = ? AND version = ?",
        (_normalize(question), version)
    ).fetchone()
    connection.close()

    if row is None:
        return None
    return {"answer": row["answer"], "documents": json.loads(row["sources"])}


def save_cached(question, version, answer, documents):
    sources = [{"filename": d["filename"], "page": d["page"]} for d in documents]
    connection = _connect()
    connection.execute(
        "INSERT OR REPLACE INTO answer_cache VALUES (?, ?, ?, ?)",
        (_normalize(question), version, answer, json.dumps(sources))
    )
    connection.commit()
    connection.close()