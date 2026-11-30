import mysql.connector
from mysql.connector import Error

DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "",
    "database": "juanbaon_db",
}

def init_db():
    conn = mysql.connector.connect(
        host=DB_CONFIG["host"],
        port=DB_CONFIG["port"],
        user=DB_CONFIG["user"],
        password=DB_CONFIG["password"],
    )
    cur = conn.cursor()
    cur.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']}")
    cur.close()
    conn.close()

    conn = mysql.connector.connect(**DB_CONFIG)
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
    init_db()
    conn = mysql.connector.connect(**DB_CONFIG)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO prediction_history (
            total_budget, days, fare, school_load, savings_pct, prev_spent,
            custom_pred, ml_pred, hybrid_pred
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (
        payload["total_budget"],
        payload["days"],
        payload["fare"],
        payload["school_load"],
        payload["savings_pct"],
        payload["prev_spent"],
        payload["custom_pred"],
        payload["ml_pred"],
        payload["hybrid_pred"],
    ))
    conn.commit()
    cur.close()
    conn.close()

def get_history(limit: int = 25):
    try:
        init_db()
        conn = mysql.connector.connect(**DB_CONFIG)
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
        return []
