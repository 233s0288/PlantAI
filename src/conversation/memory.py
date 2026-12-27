from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DB_PATH = ROOT_DIR / "data/plantai_prototype.db"

FOLLOWUP_PATTERNS = (
    "esa enfermedad",
    "ese problema",
    "cómo la trato",
    "como la trato",
    "qué hago",
    "que hago",
    "si empeora",
    "hojas de abajo",
    "hojas bajas",
    "anillos",
    "tallo",
    "sí,",
    "si,",
    "no,",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_user(username: str) -> str:
    return (username or "").strip().lower()


def _normalize_intent(intent: str | None) -> str | None:
    if intent is None:
        return None
    cleaned = intent.strip()
    return cleaned or None


def _normalize_crop(crop: str | None) -> str | None:
    if crop is None:
        return None
    cleaned = crop.strip().lower()
    if not cleaned:
        return None
    if cleaned == "jitomate":
        return "tomate"
    if cleaned in ("aji", "ají"):
        return "chile"
    if cleaned in ("chile", "tomate", "auto"):
        return cleaned
    return cleaned


def _safe_json_loads(raw: str | None, fallback):
    if not raw:
        return fallback
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, type(fallback)) else fallback
    except (TypeError, ValueError):
        return fallback


class ConversationMemory:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)

    def _ensure_column(
        self,
        conn: sqlite3.Connection,
        table: str,
        column: str,
        col_def: str,
    ) -> None:
        columns = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                title TEXT NOT NULL,
                active_intent TEXT,
                crop TEXT,
                confidence REAL,
                needs_triage INTEGER NOT NULL DEFAULT 0,
                answered_triage_json TEXT NOT NULL DEFAULT '[]',
                collected_facts_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                username TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                intent TEXT,
                citation TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            )
            """)
        self._ensure_column(conn, "conversations", "crop", "TEXT")
        self._ensure_column(
            conn, "conversations", "needs_triage", "INTEGER NOT NULL DEFAULT 0"
        )
        self._ensure_column(conn, "conversation_messages", "intent", "TEXT")
        self._ensure_column(conn, "conversation_messages", "citation", "TEXT")
        conn.commit()
        return conn

    def ensure_conversation(
        self,
        username: str,
        conversation_id: int | None = None,
        seed_title: str = "Consulta de tomate",
    ) -> dict:
        user = _normalize_user(username)
        now = _now_iso()
        title = (seed_title or "Consulta de tomate").strip()[
            :60
        ] or "Consulta de tomate"

        with closing(self._connect()) as conn:
            with conn:
                if conversation_id is not None:
                    row = conn.execute(
                        "SELECT * FROM conversations WHERE id = ? AND username = ?",
                        (conversation_id, user),
                    ).fetchone()
                    if row is not None:
                        return self._row_to_conv(row)

                cur = conn.execute(
                    """
                    INSERT INTO conversations (
                        username, title, active_intent, crop, confidence,
                        needs_triage, answered_triage_json, collected_facts_json,
                        created_at, updated_at
                    ) VALUES (?, ?, NULL, 'auto', NULL, 0, '[]', '{}', ?, ?)
                    """,
                    (user, title, now, now),
                )
                row = conn.execute(
                    "SELECT * FROM conversations WHERE id = ?",
                    (cur.lastrowid,),
                ).fetchone()
                return self._row_to_conv(row)

    def get_conversation(self, username: str, conversation_id: int) -> dict | None:
        user = _normalize_user(username)
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND username = ?",
                (conversation_id, user),
            ).fetchone()
        return self._row_to_conv(row) if row else None

    def list_conversations(self, username: str, limit: int = 25) -> list[dict]:
        user = _normalize_user(username)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT * FROM conversations
                WHERE username = ?
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (user, limit),
            ).fetchall()
        return [self._row_to_conv(r) for r in rows]

    def get_messages(
        self,
        username: str,
        conversation_id: int,
        limit: int = 12,
    ) -> list[dict]:
        user = _normalize_user(username)
        with closing(self._connect()) as conn:
            owner = conn.execute(
                "SELECT id FROM conversations WHERE id = ? AND username = ?",
                (conversation_id, user),
            ).fetchone()
            if owner is None:
                return []
            rows = conn.execute(
                """
                SELECT id, role, content, intent, citation, created_at
                FROM conversation_messages
                WHERE conversation_id = ? AND username = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, user, limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def append_message(
        self,
        username: str,
        conversation_id: int,
        role: str,
        content: str,
        intent: str | None = None,
        citation: str | None = None,
    ) -> None:
        user = _normalize_user(username)
        normalized_intent = _normalize_intent(intent)
        now = _now_iso()
        with closing(self._connect()) as conn:
            with conn:
                owner = conn.execute(
                    "SELECT id FROM conversations WHERE id = ? AND username = ?",
                    (conversation_id, user),
                ).fetchone()
                if owner is None:
                    return
                conn.execute(
                    """
                    INSERT INTO conversation_messages (
                        conversation_id, username, role, content, intent, citation, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conversation_id,
                        user,
                        role,
                        content,
                        normalized_intent,
                        citation,
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ? AND username = ?",
                    (now, conversation_id, user),
                )

    def update_state(
        self,
        username: str,
        conversation_id: int,
        *,
        active_intent: str | None,
        confidence: float | None,
        answered_questions: list[str],
        facts: dict,
        crop: str | None = None,
        needs_triage: bool | None = None,
        title: str | None = None,
    ) -> None:
        user = _normalize_user(username)
        normalized_intent = _normalize_intent(active_intent)
        normalized_crop = _normalize_crop(crop)
        now = _now_iso()
        clean_answered = [str(x) for x in (answered_questions or []) if str(x).strip()]
        clean_facts = facts if isinstance(facts, dict) else {}

        with closing(self._connect()) as conn:
            with conn:
                clauses = []
                params: list = []

                if title:
                    clauses.append("title = ?")
                    params.append(title[:60])

                clauses.append("active_intent = ?")
                params.append(normalized_intent)

                if normalized_crop is not None:
                    clauses.append("crop = ?")
                    params.append(normalized_crop)

                if needs_triage is not None:
                    clauses.append("needs_triage = ?")
                    params.append(1 if needs_triage else 0)

                clauses.extend(
                    [
                        "confidence = ?",
                        "answered_triage_json = ?",
                        "collected_facts_json = ?",
                        "updated_at = ?",
                    ]
                )
                params.extend(
                    [
                        confidence,
                        json.dumps(clean_answered[-30:], ensure_ascii=False),
                        json.dumps(clean_facts, ensure_ascii=False),
                        now,
                        conversation_id,
                        user,
                    ]
                )

                sql = f"""
                    UPDATE conversations
                    SET {", ".join(clauses)}
                    WHERE id = ? AND username = ?
                """
                conn.execute(sql, params)

    @staticmethod
    def is_followup(message: str) -> bool:
        text = (message or "").strip().lower()
        if len(text.split()) <= 6:
            return True
        return any(pat in text for pat in FOLLOWUP_PATTERNS)

    @staticmethod
    def _row_to_conv(row: sqlite3.Row) -> dict:
        data = dict(row)
        data["crop"] = _normalize_crop(data.get("crop")) or "auto"
        data["needs_triage"] = bool(data.get("needs_triage", 0))
        data["answered_triage"] = _safe_json_loads(
            data.pop("answered_triage_json", None), []
        )
        data["collected_facts"] = _safe_json_loads(
            data.pop("collected_facts_json", None), {}
        )
        return data


def rename_conversation(conn, username: str, conv_id: int, title: str) -> bool:
    clean = (title or "").strip()[:120]
    user = _normalize_user(username)
    if not clean or not user:
        return False
    cur = conn.execute(
        """
        UPDATE conversations
        SET title = ?, updated_at = ?
        WHERE id = ? AND username = ?
        """,
        (clean, _now_iso(), conv_id, user),
    )
    conn.commit()
    return cur.rowcount > 0


def delete_conversation(conn, username: str, conv_id: int) -> bool:
    user = _normalize_user(username)
    if not user:
        return False
    cur = conn.execute(
        "DELETE FROM conversations WHERE id = ? AND username = ?",
        (conv_id, user),
    )
    conn.commit()
    return cur.rowcount > 0
