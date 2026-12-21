
import sqlite3
import hashlib


# Connect to SQLite database
def get_connection():
    return sqlite3.connect("fake_job.db")


# Create database tables
def create_tables():

    conn = get_connection()
    cursor = conn.cursor()

    # User registration table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    # Job analysis history table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS job_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            job_title TEXT,
            company_name TEXT,
            prediction TEXT,
            fake_probability REAL,
            analysis_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()


# Hash password
def hash_password(password):

    return hashlib.sha256(
        password.encode()
    ).hexdigest()


# Register user
def register_user(username, email, password):

    conn = get_connection()
    cursor = conn.cursor()

    try:

        hashed_password = hash_password(password)

        cursor.execute("""
            INSERT INTO users (username, email, password)
            VALUES (?, ?, ?)
        """, (username, email, hashed_password))

        conn.commit()
        return True

    except sqlite3.IntegrityError:

        return False

    finally:
        conn.close()


# Login user
def login_user(username, password):

    conn = get_connection()
    cursor = conn.cursor()

    hashed_password = hash_password(password)

    cursor.execute("""
        SELECT id, username
        FROM users
        WHERE username = ? AND password = ?
    """, (username, hashed_password))

    user = cursor.fetchone()

    conn.close()

    return user
