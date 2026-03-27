import sqlite3
import json
import config


def init_db(db_path=config.DB_PATH):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            hyperparams TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER,
            epoch INTEGER,
            train_loss REAL,
            train_acc REAL,
            val_loss REAL,
            val_acc REAL,
            FOREIGN KEY (run_id) REFERENCES runs(id)
        )
    """)
    conn.commit()
    conn.close()


def create_run(name, hyperparams: dict, db_path=config.DB_PATH):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("INSERT INTO runs (name, hyperparams) VALUES (?, ?)",
              (name, json.dumps(hyperparams)))
    run_id = c.lastrowid
    conn.commit()
    conn.close()
    return run_id


def log_epoch(run_id, epoch, train_loss, train_acc, val_loss, val_acc, db_path=config.DB_PATH):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("""
        INSERT INTO metrics (run_id, epoch, train_loss, train_acc, val_loss, val_acc)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (run_id, epoch, train_loss, train_acc, val_loss, val_acc))
    conn.commit()
    conn.close()


def get_run_metrics(run_id, db_path=config.DB_PATH):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("""
        SELECT epoch, train_loss, train_acc, val_loss, val_acc
        FROM metrics WHERE run_id = ? ORDER BY epoch
    """, (run_id,))
    rows = c.fetchall()
    conn.close()
    return rows
