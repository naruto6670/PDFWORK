"""SQLite persistence layer for subjects, PDF documents, mistakes, and AI chat history."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from pdfwork.mistake.srs import ReviewRating, compute_next_review

DEFAULT_SUBJECTS: tuple[tuple[str, str, int], ...] = (
    ("高等数学", "#2563eb", 1),
    ("线性代数", "#7c3aed", 2),
    ("英语", "#059669", 3),
    ("电子专业课", "#d97706", 4),
)

DEFAULT_ERROR_REASONS: list[str] = [
    "计算失误",
    "公式记混",
    "思路卡壳",
    "概念不清",
    "审题偏差",
    "漏条件/边界",
    "长难句/词汇",
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _today_iso() -> str:
    return date.today().isoformat()


class MistakeDB:
    """Lightweight SQLite store (WAL mode) for the PDFWork mistake management system."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "mistakes.db"
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS subjects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    color TEXT NOT NULL DEFAULT '#2563eb',
                    sort_order INTEGER NOT NULL DEFAULT 100
                );

                CREATE TABLE IF NOT EXISTS pdf_docs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    subject_id INTEGER REFERENCES subjects(id) ON DELETE SET NULL,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    source_mode TEXT NOT NULL DEFAULT 'uploaded',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS mistakes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject_id INTEGER NOT NULL REFERENCES subjects(id) ON DELETE RESTRICT,
                    doc_id INTEGER REFERENCES pdf_docs(id) ON DELETE SET NULL,
                    source_pages TEXT NOT NULL DEFAULT '[]',
                    chapter TEXT NOT NULL DEFAULT '',
                    tags TEXT NOT NULL DEFAULT '[]',
                    error_reason TEXT NOT NULL DEFAULT '',
                    difficulty INTEGER NOT NULL DEFAULT 3,
                    question_img TEXT NOT NULL DEFAULT '',
                    question_text TEXT NOT NULL DEFAULT '',
                    answer_img TEXT NOT NULL DEFAULT '',
                    answer_text TEXT NOT NULL DEFAULT '',
                    ai_analysis TEXT NOT NULL DEFAULT '',
                    user_note TEXT NOT NULL DEFAULT '',
                    ease_factor REAL NOT NULL DEFAULT 2.5,
                    interval_days INTEGER NOT NULL DEFAULT 0,
                    repetitions INTEGER NOT NULL DEFAULT 0,
                    due_date TEXT NOT NULL,
                    last_reviewed_at TEXT,
                    mastery TEXT NOT NULL DEFAULT 'new',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ai_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mistake_id INTEGER NOT NULL REFERENCES mistakes(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model_used TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_mistakes_subject ON mistakes(subject_id);
                CREATE INDEX IF NOT EXISTS idx_mistakes_due ON mistakes(due_date);
                CREATE INDEX IF NOT EXISTS idx_mistakes_mastery ON mistakes(mastery);
                CREATE INDEX IF NOT EXISTS idx_ai_messages_mistake ON ai_messages(mistake_id);
                """
            )

            existing = conn.execute("SELECT COUNT(*) FROM subjects").fetchone()[0]
            if existing == 0:
                conn.executemany(
                    "INSERT INTO subjects (name, color, sort_order) VALUES (?, ?, ?)",
                    DEFAULT_SUBJECTS,
                )

            reasons_row = conn.execute(
                "SELECT value FROM app_settings WHERE key = 'error_reasons'"
            ).fetchone()
            if reasons_row is None:
                conn.execute(
                    "INSERT INTO app_settings (key, value) VALUES ('error_reasons', ?)",
                    (json.dumps(DEFAULT_ERROR_REASONS, ensure_ascii=False),),
                )

    # ---------- Subjects & Settings ----------

    def list_subjects(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, color, sort_order FROM subjects ORDER BY sort_order ASC, id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_subject(self, subject_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, color, sort_order FROM subjects WHERE id = ?",
                (subject_id,),
            ).fetchone()
            return dict(row) if row else None

    def create_subject(self, name: str, color: str = "#2563eb") -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("科目名称不能为空")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO subjects (name, color, sort_order) VALUES (?, ?, 50)",
                (clean_name, color.strip() or "#2563eb"),
            )
            row = conn.execute(
                "SELECT id, name, color, sort_order FROM subjects WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return dict(row)

    def delete_subject(self, subject_id: int) -> bool:
        with self._connect() as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM mistakes WHERE subject_id = ?", (subject_id,)
            ).fetchone()[0]
            if count > 0:
                raise ValueError(f"该科目下仍有 {count} 道错题，无法删除")
            cur = conn.execute("DELETE FROM subjects WHERE id = ?", (subject_id,))
            return cur.rowcount > 0

    def get_error_reasons(self) -> list[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM app_settings WHERE key = 'error_reasons'"
            ).fetchone()
            if not row:
                return list(DEFAULT_ERROR_REASONS)
            try:
                val = json.loads(row["value"])
                return [str(x) for x in val if str(x).strip()]
            except Exception:
                return list(DEFAULT_ERROR_REASONS)

    def set_error_reasons(self, reasons: list[str]) -> list[str]:
        cleaned = [r.strip() for r in reasons if r.strip()]
        if not cleaned:
            cleaned = list(DEFAULT_ERROR_REASONS)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO app_settings (key, value) VALUES ('error_reasons', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (json.dumps(cleaned, ensure_ascii=False),),
            )
        return cleaned

    # ---------- PDF Documents ----------

    def list_docs(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.*, s.name AS subject_name, s.color AS subject_color
                FROM pdf_docs d
                LEFT JOIN subjects s ON d.subject_id = s.id
                ORDER BY d.id DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_doc(self, doc_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT d.*, s.name AS subject_name
                FROM pdf_docs d
                LEFT JOIN subjects s ON d.subject_id = s.id
                WHERE d.id = ?
                """,
                (doc_id,),
            ).fetchone()
            return dict(row) if row else None

    def add_doc(
        self,
        *,
        title: str,
        file_path: str,
        subject_id: int | None,
        page_count: int,
        source_mode: str = "uploaded",
    ) -> dict[str, Any]:
        now = _now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO pdf_docs (title, file_path, subject_id, page_count, source_mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (title.strip(), file_path, subject_id, page_count, source_mode, now),
            )
            doc_id = int(cur.lastrowid)
        return self.get_doc(doc_id)  # type: ignore[return-value]

    def delete_doc(self, doc_id: int) -> dict[str, Any] | None:
        doc = self.get_doc(doc_id)
        if not doc:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM pdf_docs WHERE id = ?", (doc_id,))
        return doc

    # ---------- Mistakes ----------

    @staticmethod
    def _decode_mistake_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for json_col in ("tags", "source_pages"):
            raw = item.get(json_col) or "[]"
            try:
                item[json_col] = json.loads(raw)
            except Exception:
                item[json_col] = []
        return item

    def create_mistake(
        self,
        *,
        subject_id: int,
        doc_id: int | None = None,
        source_pages: list[int] | None = None,
        chapter: str = "",
        tags: list[str] | None = None,
        error_reason: str = "",
        difficulty: int = 3,
        question_img: str = "",
        question_text: str = "",
        answer_img: str = "",
        answer_text: str = "",
        user_note: str = "",
    ) -> dict[str, Any]:
        now = _now_iso()
        today = _today_iso()
        diff = max(1, min(5, int(difficulty or 3)))
        clean_tags = [t.strip() for t in (tags or []) if t.strip()]
        pages = sorted({int(p) for p in (source_pages or [])})

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO mistakes (
                    subject_id, doc_id, source_pages, chapter, tags, error_reason, difficulty,
                    question_img, question_text, answer_img, answer_text, ai_analysis, user_note,
                    ease_factor, interval_days, repetitions, due_date, mastery, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, 2.5, 0, 0, ?, 'new', ?, ?)
                """,
                (
                    subject_id,
                    doc_id,
                    json.dumps(pages),
                    chapter.strip(),
                    json.dumps(clean_tags, ensure_ascii=False),
                    error_reason.strip(),
                    diff,
                    question_img,
                    question_text.strip(),
                    answer_img,
                    answer_text.strip(),
                    user_note.strip(),
                    today,
                    now,
                    now,
                ),
            )
            mid = int(cur.lastrowid)
        return self.get_mistake(mid)  # type: ignore[return-value]

    def get_mistake(self, mistake_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT m.*, s.name AS subject_name, s.color AS subject_color, d.title AS doc_title
                FROM mistakes m
                JOIN subjects s ON m.subject_id = s.id
                LEFT JOIN pdf_docs d ON m.doc_id = d.id
                WHERE m.id = ?
                """,
                (mistake_id,),
            ).fetchone()
            return self._decode_mistake_row(row) if row else None

    def list_mistakes(
        self,
        *,
        subject_id: int | None = None,
        chapter: str | None = None,
        error_reason: str | None = None,
        mastery: str | None = None,
        query: str | None = None,
        due_only: bool = False,
        ids: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []

        if subject_id is not None:
            clauses.append("m.subject_id = ?")
            params.append(subject_id)
        if chapter:
            clauses.append("m.chapter LIKE ?")
            params.append(f"%{chapter.strip()}%")
        if error_reason:
            clauses.append("m.error_reason = ?")
            params.append(error_reason.strip())
        if mastery:
            clauses.append("m.mastery = ?")
            params.append(mastery.strip())
        if due_only:
            clauses.append("m.due_date <= ?")
            params.append(_today_iso())
        if query and query.strip():
            q = f"%{query.strip()}%"
            clauses.append(
                "(m.question_text LIKE ? OR m.chapter LIKE ? OR m.tags LIKE ? "
                "OR m.user_note LIKE ? OR m.ai_analysis LIKE ? OR m.error_reason LIKE ?)"
            )
            params.extend([q, q, q, q, q, q])
        if ids:
            placeholders = ",".join("?" for _ in ids)
            clauses.append(f"m.id IN ({placeholders})")
            params.extend(ids)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_sql = (
            "ORDER BY m.due_date ASC, m.repetitions ASC, m.id ASC"
            if due_only
            else "ORDER BY m.id DESC"
        )

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT m.*, s.name AS subject_name, s.color AS subject_color, d.title AS doc_title
                FROM mistakes m
                JOIN subjects s ON m.subject_id = s.id
                LEFT JOIN pdf_docs d ON m.doc_id = d.id
                {where_sql}
                {order_sql}
                """,
                params,
            ).fetchall()
            return [self._decode_mistake_row(r) for r in rows]

    def update_mistake(self, mistake_id: int, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "subject_id",
            "chapter",
            "tags",
            "error_reason",
            "difficulty",
            "question_img",
            "question_text",
            "answer_img",
            "answer_text",
            "ai_analysis",
            "user_note",
            "mastery",
            "due_date",
        }
        updates: list[str] = []
        params: list[Any] = []
        for k, v in fields.items():
            if k not in allowed or v is None:
                continue
            if k == "tags":
                v = json.dumps([str(t).strip() for t in v if str(t).strip()], ensure_ascii=False)
            elif k == "difficulty":
                v = max(1, min(5, int(v)))
            updates.append(f"{k} = ?")
            params.append(v)

        if not updates:
            return self.get_mistake(mistake_id)

        updates.append("updated_at = ?")
        params.append(_now_iso())
        params.append(mistake_id)

        with self._connect() as conn:
            conn.execute(f"UPDATE mistakes SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_mistake(mistake_id)

    def delete_mistake(self, mistake_id: int) -> dict[str, Any] | None:
        existing = self.get_mistake(mistake_id)
        if not existing:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM mistakes WHERE id = ?", (mistake_id,))
        return existing

    def record_review(
        self,
        mistake_id: int,
        rating: ReviewRating,
        *,
        today: date | None = None,
    ) -> dict[str, Any] | None:
        item = self.get_mistake(mistake_id)
        if not item:
            return None
        srs = compute_next_review(
            ease_factor=item["ease_factor"],
            interval_days=item["interval_days"],
            repetitions=item["repetitions"],
            rating=rating,
            today=today,
        )
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE mistakes
                SET ease_factor = ?, interval_days = ?, repetitions = ?, due_date = ?,
                    last_reviewed_at = ?, mastery = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    srs.ease_factor,
                    srs.interval_days,
                    srs.repetitions,
                    srs.due_date,
                    now,
                    srs.mastery,
                    now,
                    mistake_id,
                ),
            )
        return self.get_mistake(mistake_id)

    # ---------- AI Follow-up Messages ----------

    def list_messages(self, mistake_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, mistake_id, role, content, model_used, created_at
                FROM ai_messages
                WHERE mistake_id = ?
                ORDER BY id ASC
                """,
                (mistake_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_message(
        self, mistake_id: int, role: str, content: str, model_used: str = ""
    ) -> dict[str, Any]:
        now = _now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO ai_messages (mistake_id, role, content, model_used, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (mistake_id, role, content, model_used, now),
            )
            row = conn.execute(
                "SELECT id, mistake_id, role, content, model_used, created_at FROM ai_messages WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return dict(row)

    def clear_messages(self, mistake_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM ai_messages WHERE mistake_id = ?", (mistake_id,))

    # ---------- Dashboard Overview ----------

    def get_overview(self) -> dict[str, Any]:
        today = _today_iso()
        subjects = self.list_subjects()
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM mistakes").fetchone()[0]
            due_today = conn.execute(
                "SELECT COUNT(*) FROM mistakes WHERE due_date <= ?", (today,)
            ).fetchone()[0]
            mastered = conn.execute(
                "SELECT COUNT(*) FROM mistakes WHERE mastery = 'mastered'"
            ).fetchone()[0]
            per_sub = conn.execute(
                """
                SELECT subject_id,
                       COUNT(*) AS total,
                       SUM(CASE WHEN due_date <= ? THEN 1 ELSE 0 END) AS due_count,
                       SUM(CASE WHEN mastery = 'mastered' THEN 1 ELSE 0 END) AS mastered_count
                FROM mistakes
                GROUP BY subject_id
                """,
                (today,),
            ).fetchall()

        sub_map = {int(r["subject_id"]): dict(r) for r in per_sub}
        for s in subjects:
            stats = sub_map.get(int(s["id"]), {})
            s["total"] = int(stats.get("total") or 0)
            s["due_count"] = int(stats.get("due_count") or 0)
            s["mastered_count"] = int(stats.get("mastered_count") or 0)

        return {
            "total_mistakes": int(total),
            "due_today": int(due_today),
            "mastered": int(mastered),
            "subjects": subjects,
            "error_reasons": self.get_error_reasons(),
        }
