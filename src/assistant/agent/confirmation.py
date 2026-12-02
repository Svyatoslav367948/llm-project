"""Локальное хранение заказов, ожидающих подтверждения."""

import hashlib
import json
import sqlite3

from assistant.infra.config import Settings


def _connect() -> sqlite3.Connection:
    directory = Settings.from_env().artifacts_dir
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "pending_orders.sqlite3", timeout=10)
    db.execute(
        "CREATE TABLE IF NOT EXISTS pending_orders "
        "(question_hash TEXT PRIMARY KEY, action TEXT NOT NULL, status TEXT NOT NULL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS order_history "
        "(id INTEGER PRIMARY KEY, question_hash TEXT NOT NULL, action TEXT NOT NULL, status TEXT NOT NULL)"
    )
    return db


def _key(question: str) -> str:
    return hashlib.sha256(question.encode("utf-8")).hexdigest()


def exists(question: str) -> bool:
    with _connect() as db:
        return (
            db.execute("SELECT 1 FROM pending_orders WHERE question_hash = ?", (_key(question),)).fetchone() is not None
        )


def prepare(question: str, action: dict) -> bool:
    """Сохраняет действие; существующее неподтверждённое действие не подменяется."""
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        key = _key(question)
        row = db.execute("SELECT action, status FROM pending_orders WHERE question_hash = ?", (key,)).fetchone()
        encoded = json.dumps(action, ensure_ascii=False, sort_keys=True)
        if row is not None:
            if row[1] == "pending":
                return row[0] == encoded
            if row[1] != "completed":
                return False
            db.execute("INSERT INTO order_history (question_hash, action, status) VALUES (?, ?, ?)", (key, *row))
            db.execute(
                "UPDATE pending_orders SET action = ?, status = 'pending' WHERE question_hash = ?", (encoded, key)
            )
            return True
        db.execute("INSERT INTO pending_orders VALUES (?, ?, 'pending')", (key, encoded))
        return True


def claim(question: str) -> dict | None:
    """Однократно резервирует сохранённое действие перед обращением к ERP."""
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        key = _key(question)
        row = db.execute(
            "SELECT action FROM pending_orders WHERE question_hash = ? AND status = 'pending'", (key,)
        ).fetchone()
        if row is None:
            return None
        db.execute("UPDATE pending_orders SET status = 'claimed' WHERE question_hash = ?", (key,))
        return json.loads(row[0])


def complete(question: str) -> None:
    """Разрешает новую заявку только после известного результата ERP."""
    with _connect() as db:
        db.execute(
            "UPDATE pending_orders SET status = 'completed' WHERE question_hash = ? AND status = 'claimed'",
            (_key(question),),
        )
