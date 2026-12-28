from datetime import datetime, timezone
import hashlib
import secrets
import sqlite3
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from src.conversacion.memory import ConversationMemory
from src.conversacion.memory import delete_conversation as borrar_conv_bd

CARPETA_RAIZ = Path(__file__).resolve().parents[2]
RUTA_BD = CARPETA_RAIZ / "data/plantai_prototype.db"

router = APIRouter(prefix="/session", tags=["session-history"])

# Token -> usuario (suficiente para prototipo local)
TOKENS_ACTIVOS: dict[str, str] = {}


def _abrir_conexion() -> sqlite3.Connection:
    RUTA_BD.parent.mkdir(parents=True, exist_ok=True)
    conexion = sqlite3.connect(RUTA_BD)
    conexion.row_factory = sqlite3.Row
    conexion.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """)
    conexion.execute("""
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
    conexion.commit()
    return conexion


def _cifrar_password(password: str, sal: str) -> str:
    resumen = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), sal.encode("utf-8"), 100_000
    )
    return f"{sal}${resumen.hex()}"


def _verificar_password(password: str, guardado: str) -> bool:
    try:
        sal, _ = guardado.split("$", 1)
    except ValueError:
        return False
    return secrets.compare_digest(_cifrar_password(password, sal), guardado)


def _usuario_actual(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Sesion requerida.")
    token = authorization.split(" ", 1)[1].strip()
    usuario = TOKENS_ACTIVOS.get(token)
    if not usuario:
        raise HTTPException(status_code=401, detail="Token invalido o sesion cerrada.")
    return usuario


class AuthRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=40)
    password: str = Field(..., min_length=4, max_length=128)


class HistoryCreateRequest(BaseModel):
    filename: str = Field(..., min_length=1)
    predicted_label: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


@router.post("/login")
def login_or_register_demo(req: AuthRequest) -> dict:
    usuario = req.username.strip().lower()
    ahora = datetime.now(timezone.utc).isoformat()

    with _abrir_conexion() as conexion:
        fila = conexion.execute(
            "SELECT password_hash FROM users WHERE username = ?", (usuario,)
        ).fetchone()
        if fila is None:
            # Alta automatica en el primer acceso
            conexion.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (usuario, _cifrar_password(req.password, secrets.token_hex(8)), ahora),
            )
            conexion.commit()
        elif not _verificar_password(req.password, fila["password_hash"]):
            raise HTTPException(status_code=401, detail="Credenciales incorrectas.")

    token = secrets.token_urlsafe(24)
    TOKENS_ACTIVOS[token] = usuario
    return {"token": token, "username": usuario}


@router.post("/logout")
def logout(authorization: str | None = Header(default=None)) -> dict:
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        TOKENS_ACTIVOS.pop(token, None)
    return {"status": "logged_out"}


@router.get("/history")
def list_history(authorization: str | None = Header(default=None)) -> dict:
    usuario = _usuario_actual(authorization)
    with _abrir_conexion() as conexion:
        filas = conexion.execute(
            """
            SELECT id, username, filename, predicted_label, confidence, created_at
            FROM analysis_history
            WHERE username = ?
            ORDER BY id DESC
            """,
            (usuario,),
        ).fetchall()
    return {"items": [dict(f) for f in filas]}


@router.post("/history", status_code=201)
def create_history(
    payload: HistoryCreateRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    usuario = _usuario_actual(authorization)
    ahora = datetime.now(timezone.utc).isoformat()

    with _abrir_conexion() as conexion:
        cursor = conexion.execute(
            """
            INSERT INTO analysis_history (username, filename, predicted_label, confidence, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                usuario,
                payload.filename,
                payload.predicted_label,
                round(payload.confidence, 4),
                ahora,
            ),
        )
        conexion.commit()
        id_registro = cursor.lastrowid

    return {
        "id": id_registro,
        "username": usuario,
        "filename": payload.filename,
        "predicted_label": payload.predicted_label,
        "confidence": round(payload.confidence, 4),
        "created_at": ahora,
    }


@router.delete("/history/{record_id}")
def delete_history(
    record_id: int, authorization: str | None = Header(default=None)
) -> dict:
    usuario = _usuario_actual(authorization)
    with _abrir_conexion() as conexion:
        fila = conexion.execute(
            "SELECT username FROM analysis_history WHERE id = ?",
            (record_id,),
        ).fetchone()
        if fila is None:
            raise HTTPException(status_code=404, detail="Registro no encontrado.")
        if fila["username"] != usuario:
            raise HTTPException(
                status_code=403, detail="Solo puedes eliminar tus propios registros."
            )
        conexion.execute("DELETE FROM analysis_history WHERE id = ?", (record_id,))
        conexion.commit()
    return {"deleted": True, "id": record_id}


conversation_memory = ConversationMemory(RUTA_BD)


def resolve_optional_user(authorization: str | None) -> str | None:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    token = authorization.split(" ", 1)[1].strip()
    return TOKENS_ACTIVOS.get(token)


@router.get("/conversations")
def list_conversations(authorization: str | None = Header(default=None)) -> dict:
    usuario = _usuario_actual(authorization)
    return {"items": conversation_memory.list_conversations(usuario)}


@router.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(
    conversation_id: int,
    authorization: str | None = Header(default=None),
) -> dict:
    usuario = _usuario_actual(authorization)
    conv = conversation_memory.get_conversation(usuario, conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversacion no encontrada.")
    return {
        "conversation": conv,
        "items": conversation_memory.get_messages(usuario, conversation_id, limit=50),
    }


@router.delete("/conversations/{conversation_id}")
def delete_conversation_endpoint(
    conversation_id: int,
    authorization: str | None = Header(default=None),
) -> dict:
    usuario = _usuario_actual(authorization)
    with conversation_memory._connect() as conexion:
        borrada = borrar_conv_bd(conexion, usuario, conversation_id)
    if not borrada:
        raise HTTPException(status_code=404, detail="Conversacion no encontrada.")
    return {"ok": True, "deleted_id": conversation_id}


class ConversationRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


@router.patch("/conversations/{conversation_id}")
def rename_conversation_endpoint(
    conversation_id: int,
    payload: ConversationRenameRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    usuario = _usuario_actual(authorization)
    titulo = payload.title.strip()
    if not titulo:
        raise HTTPException(status_code=400, detail="El titulo no puede estar vacio.")

    ahora = datetime.now(timezone.utc).isoformat()
    with conversation_memory._connect() as conexion:
        cursor = conexion.execute(
            """
            UPDATE conversations
            SET title = ?, updated_at = ?
            WHERE id = ? AND username = ?
            """,
            (titulo, ahora, conversation_id, usuario),
        )
        conexion.commit()

    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail="Conversacion no encontrada.")

    conv = conversation_memory.get_conversation(usuario, conversation_id)
    return {"ok": True, "id": conversation_id, "title": titulo, "conversation": conv}
