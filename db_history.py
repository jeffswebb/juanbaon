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
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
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
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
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


def get_history(limit: int = 25):
    try:
        init_db()
        conn = _try_mysql_conn(include_db=True)
        cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT id, total_budget, days, fare, school_load, savings_pct,
                   prev_spent, custom_pred, ml_pred, hybrid_pred, created_at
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
                       prev_spent, custom_pred, ml_pred, hybrid_pred, created_at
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