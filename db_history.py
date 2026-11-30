import os
import sqlite3
import mysql.connector
from mysql.connector import Error

DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "",
    "database": "juanbaon_db",
    "connection_timeout": 2,
}

SQLITE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "juanbaon_history.db")

SAMPLE_ROWS = [
    (1000.0, 5, 40.0, 25.0, 15.0, 110.0, 138.50, 146.20, 143.51, 140.00, "2026-11-30 08:15:00"),
    (800.0, 5, 20.0, 15.0, 20.0, 85.0, 96.40, 102.80, 100.56, 98.00, "2026-11-30 09:00:00"),
    (1200.0, 4, 70.0, 50.0, 10.0, 160.0, 224.10, 231.50, 228.91, None, "2026-11-30 10:30:00"),
]


def _sqlite_conn():
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            total_budget REAL,
            days INTEGER,
            fare REAL,
            school_load REAL,
            savings_pct REAL,
            prev_spent REAL,
            custom_pred REAL,
            ml_pred REAL,
            hybrid_pred REAL,
            actual_spent REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cols = [c[1] for c in cur.execute("PRAGMA table_info(prediction_history)").fetchall()]
    if "actual_spent" not in cols:
        cur.execute("ALTER TABLE prediction_history ADD COLUMN actual_spent REAL")

    existing = cur.execute("SELECT COUNT(*) AS cnt FROM prediction_history").fetchone()["cnt"]
    if existing == 0:
        cur.executemany("""
            INSERT INTO prediction_history (
                total_budget, days, fare, school_load, savings_pct, prev_spent,
                custom_pred, ml_pred, hybrid_pred, actual_spent, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, SAMPLE_ROWS)
    conn.commit()
    return conn


def _try_mysql_conn(include_db: bool = True):
    cfg = {
        "host": os.environ.get("DB_HOST", DB_CONFIG["host"]),
        "port": int(os.environ.get("DB_PORT", DB_CONFIG["port"])),
        "user": os.environ.get("DB_USER", DB_CONFIG["user"]),
        "password": os.environ.get("DB_PASSWORD", DB_CONFIG["password"]),
        "connection_timeout": DB_CONFIG["connection_timeout"],
    }
    if include_db:
        cfg["database"] = os.environ.get("DB_NAME", DB_CONFIG["database"])
    return mysql.connector.connect(**cfg)


def init_db():
    conn = _try_mysql_conn(include_db=False)
    cur = conn.cursor()
    db_name = os.environ.get("DB_NAME", DB_CONFIG["database"])
    cur.execute(f"CREATE DATABASE IF NOT EXISTS {db_name}")
    conn.commit()
    cur.close()
    conn.close()

    conn = _try_mysql_conn(include_db=True)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INT AUTO_INCREMENT PRIMARY KEY,
            total_budget DOUBLE,
            days INT,
            fare DOUBLE,
            school_load DOUBLE,
            savings_pct DOUBLE,
            prev_spent DOUBLE,
            custom_pred DOUBLE,
            ml_pred DOUBLE,
            hybrid_pred DOUBLE,
            actual_spent DOUBLE NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cur.execute("SHOW COLUMNS FROM prediction_history LIKE 'actual_spent'")
    if cur.fetchone() is None:
        cur.execute("ALTER TABLE prediction_history ADD COLUMN actual_spent DOUBLE NULL")
    conn.commit()
    cur.close()
    conn.close()


def save_prediction(payload: dict):
    params = (
        payload["total_budget"],
        payload["days"],
        payload["fare"],
        payload["school_load"],
        payload["savings_pct"],
        payload["prev_spent"],
        payload["custom_pred"],
        payload["ml_pred"],
        payload["hybrid_pred"],
    )
    try:
        init_db()
        conn = _try_mysql_conn(include_db=True)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO prediction_history (
                total_budget, days, fare, school_load, savings_pct, prev_spent,
                custom_pred, ml_pred, hybrid_pred
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, params)
        conn.commit()
        cur.close()
        conn.close()
    except Error:
        conn = _sqlite_conn()
        try:
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO prediction_history (
                    total_budget, days, fare, school_load, savings_pct, prev_spent,
                    custom_pred, ml_pred, hybrid_pred
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, params)
            conn.commit()
        finally:
            conn.close()


def update_actual_spent(record_id: int, actual_spent: float):
    rec_id = int(record_id)
    val = float(actual_spent)
    try:
        init_db()
        conn = _try_mysql_conn(include_db=True)
        cur = conn.cursor()
        cur.execute("UPDATE prediction_history SET actual_spent = %s WHERE id = %s", (val, rec_id))
        conn.commit()
        cur.close()
        conn.close()
    except Error:
        conn = _sqlite_conn()
        try:
            cur = conn.cursor()
            cur.execute("UPDATE prediction_history SET actual_spent = ? WHERE id = ?", (val, rec_id))
            conn.commit()
        finally:
            conn.close()


def get_history(limit: int = 25):
    try:
        init_db()
        conn = _try_mysql_conn(include_db=True)
        cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT id, total_budget, days, fare, school_load, savings_pct,
                   prev_spent, custom_pred, ml_pred, hybrid_pred, actual_spent, created_at
            FROM prediction_history
            ORDER BY id DESC
            LIMIT %s
        """, (limit,))
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return rows
    except Error:
        conn = _sqlite_conn()
        try:
            cur = conn.cursor()
            cur.execute("""
                SELECT id, total_budget, days, fare, school_load, savings_pct,
                       prev_spent, custom_pred, ml_pred, hybrid_pred, actual_spent, created_at
                FROM prediction_history
                ORDER BY id DESC
                LIMIT ?
            """, (limit,))
            return [dict(r) for r in cur.fetchall()]
        finally:
            conn.close()


def delete_prediction(record_id: int):
    rec_id = int(record_id)
    try:
        conn = _try_mysql_conn(include_db=True)
        cur = conn.cursor()
        cur.execute("DELETE FROM prediction_history WHERE id = %s", (rec_id,))
        conn.commit()
        cur.close()
        conn.close()
    except Error:
        conn = _sqlite_conn()
        try:
            cur = conn.cursor()
            cur.execute("DELETE FROM prediction_history WHERE id = ?", (rec_id,))
            conn.commit()
        finally:
            conn.close()