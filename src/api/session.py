from datetime import datetime, timezone
import hashlib
import secrets
import sqlite3
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from src.conversation.memory import ConversationMemory
from src.conversation.memory import delete_conversation as db_delete_conversation

ROOT_DIR = Path(__file__).resolve().parents[2]
DB_PATH = ROOT_DIR / "data/plantai_prototype.db"

router = APIRouter(prefix="/session", tags=["session-history"])

# Token -> username (suficiente para prototipo local; en producción usar JWT/Redis)
ACTIVE_TOKENS: dict[str, str] = {}


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS analysis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            filename TEXT NOT NULL,
            predicted_label TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (username) REFERENCES users(username)
        )
        """)
    conn.commit()
    return conn


def _hash_password(password: str, salt: str) -> str:
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000
    )
    return f"{salt}${digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt, expected = stored.split("$", 1)
    except ValueError:
        return False
    return secrets.compare_digest(_hash_password(password, salt), stored)


def _current_user(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Sesión requerida.")
    token = authorization.split(" ", 1)[1].strip()
    username = ACTIVE_TOKENS.get(token)
    if not username:
        raise HTTPException(status_code=401, detail="Token inválido o sesión cerrada.")
    return username


class AuthRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=40)
    password: str = Field(..., min_length=4, max_length=128)


class HistoryCreateRequest(BaseModel):
    filename: str = Field(..., min_length=1)
    predicted_label: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


@router.post("/login")
def login_or_register_demo(req: AuthRequest) -> dict:
    username = req.username.strip().lower()
    now = datetime.now(timezone.utc).isoformat()

    with _get_conn() as conn:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE username = ?", (username,)
        ).fetchone()
        if row is None:
            # Alta rápida de prototipo en el primer acceso
            conn.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, _hash_password(req.password, secrets.token_hex(8)), now),
            )
            conn.commit()
        elif not _verify_password(req.password, row["password_hash"]):
            raise HTTPException(status_code=401, detail="Credenciales incorrectas.")

    token = secrets.token_urlsafe(24)
    ACTIVE_TOKENS[token] = username
    return {"token": token, "username": username}


@router.post("/logout")
def logout(authorization: str | None = Header(default=None)) -> dict:
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        ACTIVE_TOKENS.pop(token, None)
    return {"status": "logged_out"}


@router.get("/history")
def list_history(authorization: str | None = Header(default=None)) -> dict:
    username = _current_user(authorization)
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, username, filename, predicted_label, confidence, created_at
            FROM analysis_history
            WHERE username = ?
            ORDER BY id DESC
            """,
            (username,),
        ).fetchall()
    return {"items": [dict(r) for r in rows]}


@router.post("/history", status_code=201)
def create_history(
    payload: HistoryCreateRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    username = _current_user(authorization)
    now = datetime.now(timezone.utc).isoformat()

    with _get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO analysis_history (username, filename, predicted_label, confidence, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                username,
                payload.filename,
                payload.predicted_label,
                round(payload.confidence, 4),
                now,
            ),
        )
        conn.commit()
        record_id = cur.lastrowid

    return {
        "id": record_id,
        "username": username,
        "filename": payload.filename,
        "predicted_label": payload.predicted_label,
        "confidence": round(payload.confidence, 4),
        "created_at": now,
    }


@router.delete("/history/{record_id}")
def delete_history(
    record_id: int, authorization: str | None = Header(default=None)
) -> dict:
    username = _current_user(authorization)
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT username FROM analysis_history WHERE id = ?",
            (record_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Registro no encontrado.")
        if row["username"] != username:
            raise HTTPException(
                status_code=403, detail="Solo puedes eliminar tus propios registros."
            )
        conn.execute("DELETE FROM analysis_history WHERE id = ?", (record_id,))
        conn.commit()
    return {"deleted": True, "id": record_id}


conversation_memory = ConversationMemory(DB_PATH)


def resolve_optional_user(authorization: str | None) -> str | None:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    token = authorization.split(" ", 1)[1].strip()
    return ACTIVE_TOKENS.get(token)


@router.get("/conversations")
def list_conversations(authorization: str | None = Header(default=None)) -> dict:
    username = _current_user(authorization)
    return {"items": conversation_memory.list_conversations(username)}


@router.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(
    conversation_id: int,
    authorization: str | None = Header(default=None),
) -> dict:
    username = _current_user(authorization)
    conv = conversation_memory.get_conversation(username, conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversación no encontrada.")
    return {
        "conversation": conv,
        "items": conversation_memory.get_messages(username, conversation_id, limit=50),
    }


@router.delete("/conversations/{conversation_id}")
def delete_conversation_endpoint(
    conversation_id: int,
    authorization: str | None = Header(default=None),
) -> dict:
    username = _current_user(authorization)
    with conversation_memory._connect() as conn:
        deleted = db_delete_conversation(conn, username, conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversación no encontrada")
    return {"ok": True, "deleted_id": conversation_id}


class ConversationRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


@router.patch("/conversations/{conversation_id}")
def rename_conversation_endpoint(
    conversation_id: int,
    payload: ConversationRenameRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    username = _current_user(authorization)
    title = payload.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="El título no puede estar vacío.")

    now = datetime.now(timezone.utc).isoformat()
    with conversation_memory._connect() as conn:
        cur = conn.execute(
            """
            UPDATE conversations
            SET title = ?, updated_at = ?
            WHERE id = ? AND username = ?
            """,
            (title, now, conversation_id, username),
        )
        conn.commit()

    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Conversación no encontrada.")

    conv = conversation_memory.get_conversation(username, conversation_id)
    return {"ok": True, "id": conversation_id, "title": title, "conversation": conv}
