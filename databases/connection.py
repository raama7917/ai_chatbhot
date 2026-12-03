import sqlite3

from config.settings import DATABASE_PATH

def get_connection():

    connection = sqlite3.connect(str(DATABASE_PATH),
                    check_same_thread=False,
    )

    connection.row_factory = sqlite3.Row

    return connection

def initialize_database():
    connection = get_connection()
    cursor = connection.cursor()

    # Create the documents table if it doesn't exist
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            content TEXT NOT NULL
        )
    ''')

    connection.commit()
    connection.close()
    
