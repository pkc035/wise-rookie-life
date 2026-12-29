"""대화, 기억, 프로필을 이 컴퓨터의 SQLite 파일에만 저장한다."""

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS profile (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    nickname TEXT NOT NULL, job TEXT NOT NULL, start_date TEXT NOT NULL,
    memory_on INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, role TEXT NOT NULL, text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY, text TEXT NOT NULL,
    follow_up_on TEXT, follow_up_question TEXT,
    asked INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS greetings (day TEXT PRIMARY KEY);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(SCHEMA)
        path.chmod(0o600)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def _rows(self, sql: str, args=()) -> list[dict]:
        with self._db() as db:
            return [dict(r) for r in db.execute(sql, args)]

    # 프로필
    def profile(self) -> dict | None:
        rows = self._rows("SELECT nickname, job, start_date, memory_on FROM profile")
        return {**rows[0], "memory_on": bool(rows[0]["memory_on"])} if rows else None

    def save_profile(self, nickname: str, job: str, start_date: date, memory_on: bool):
        with self._db() as db:
            db.execute(
                "INSERT OR REPLACE INTO profile VALUES (1, ?, ?, ?, ?)",
                (nickname, job, start_date.isoformat(), int(memory_on)),
            )

    # 대화
    def messages(self, limit: int = 200) -> list[dict]:
        rows = self._rows(
            "SELECT id, role, text, created_at FROM messages ORDER BY id DESC LIMIT ?", (limit,)
        )
        return rows[::-1]

    def add_messages(self, *items: tuple[str, str]):
        with self._db() as db:
            db.executemany(
                "INSERT INTO messages (role, text, created_at) VALUES (?, ?, ?)",
                [(role, text, _now()) for role, text in items],
            )

    # 기억
    def notes(self) -> list[dict]:
        return self._rows("SELECT * FROM notes ORDER BY id DESC")

    def add_note(self, text: str, follow_up_on: date | None, question: str | None):
        with self._db() as db:
            db.execute(
                "INSERT INTO notes (text, follow_up_on, follow_up_question, created_at)"
                " VALUES (?, ?, ?, ?)",
                (text, follow_up_on.isoformat() if follow_up_on else None, question, _now()),
            )

    def delete_note(self, note_id: int):
        with self._db() as db:
            db.execute("DELETE FROM notes WHERE id = ?", (note_id,))

    def take_due_note(self, today: date) -> dict | None:
        """오늘까지 물어봐야 할 기억 하나를 꺼내고, 다시 묻지 않게 표시한다."""
        with self._db() as db:
            row = db.execute(
                "SELECT * FROM notes WHERE asked = 0 AND follow_up_question IS NOT NULL"
                " AND follow_up_on <= ? ORDER BY follow_up_on, id LIMIT 1",
                (today.isoformat(),),
            ).fetchone()
            if row:
                db.execute("UPDATE notes SET asked = 1 WHERE id = ?", (row["id"],))
        return dict(row) if row else None

    def claim_greeting(self, today: date) -> bool:
        """오늘 첫 방문이면 True."""
        with self._db() as db:
            cur = db.execute("INSERT OR IGNORE INTO greetings VALUES (?)", (today.isoformat(),))
            return cur.rowcount == 1

    def wipe(self):
        with self._db() as db:
            for table in ("profile", "messages", "notes", "greetings"):
                db.execute(f"DELETE FROM {table}")
