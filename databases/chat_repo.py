from databases.connection import get_connection


def _ensure_messages_table(cursor):
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL
        )
    ''')


def save_messages(session_id: str, role: str, message: str):
    connection = get_connection()
    cursor = connection.cursor()

    _ensure_messages_table(cursor)

    cursor.execute('''
        INSERT INTO messages (session_id, role, content)
        VALUES (?, ?, ?)
    ''', (session_id, role, message))

    connection.commit()
    connection.close()


def get_messages(session_id: str):
    connection = get_connection()
    cursor = connection.cursor()

    _ensure_messages_table(cursor)

    # Retrieve messages for the given session_id
    cursor.execute('''
        SELECT role, content FROM messages
        WHERE session_id = ?
        ORDER BY id ASC
    ''', (session_id,))

    messages = [{'role': row['role'], 'message': row['content']} for row in cursor.fetchall()]

    connection.close()
    return messages

def clear_messages(session_id: str):
    connection = get_connection()
    cursor = connection.cursor()

    _ensure_messages_table(cursor)

    # Delete messages for the given session_id
    cursor.execute('''
        DELETE FROM messages
        WHERE session_id = ?
    ''', (session_id,))

    connection.commit()
    connection.close()