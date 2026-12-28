from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path

CARPETA_RAIZ = Path(__file__).resolve().parents[2]
RUTA_BD = CARPETA_RAIZ / "data/plantai_prototype.db"

FRASES_SEGUIMIENTO = (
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


def _fecha_actual() -> str:
    return datetime.now(timezone.utc).isoformat()


def _limpiar_usuario(usuario: str) -> str:
    return (usuario or "").strip().lower()


def _limpiar_intencion(intencion: str | None) -> str | None:
    if intencion is None:
        return None
    limpia = intencion.strip()
    return limpia or None


def _limpiar_cultivo(cultivo: str | None) -> str | None:
    if cultivo is None:
        return None
    limpio = cultivo.strip().lower()
    if not limpio:
        return None
    if limpio == "jitomate":
        return "tomate"
    if limpio in ("aji", "ají"):
        return "chile"
    return limpio


def _leer_json_seguro(texto: str | None, respaldo):
    if not texto:
        return respaldo
    try:
        datos = json.loads(texto)
        return datos if isinstance(datos, type(respaldo)) else respaldo
    except (TypeError, ValueError):
        return respaldo


class ConversationMemory:
    """Guarda conversaciones, mensajes y estado de triaje en SQLite."""

    def __init__(self, db_path: Path = RUTA_BD) -> None:
        self.db_path = Path(db_path)

    def _asegurar_columna(
        self,
        conexion: sqlite3.Connection,
        tabla: str,
        columna: str,
        definicion: str,
    ) -> None:
        columnas = {
            fila["name"]
            for fila in conexion.execute(f"PRAGMA table_info({tabla})").fetchall()
        }
        if columna not in columnas:
            conexion.execute(f"ALTER TABLE {tabla} ADD COLUMN {columna} {definicion}")

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conexion = sqlite3.connect(self.db_path)
        conexion.row_factory = sqlite3.Row
        conexion.execute("PRAGMA foreign_keys = ON")
        conexion.execute("""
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
        conexion.execute("""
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
        self._asegurar_columna(conexion, "conversations", "crop", "TEXT")
        self._asegurar_columna(
            conexion, "conversations", "needs_triage", "INTEGER NOT NULL DEFAULT 0"
        )
        self._asegurar_columna(conexion, "conversation_messages", "intent", "TEXT")
        self._asegurar_columna(conexion, "conversation_messages", "citation", "TEXT")
        conexion.commit()
        return conexion

    def ensure_conversation(
        self,
        username: str,
        conversation_id: int | None = None,
        seed_title: str = "Consulta de tomate",
    ) -> dict:
        usuario = _limpiar_usuario(username)
        ahora = _fecha_actual()
        titulo = (seed_title or "Consulta de tomate").strip()[:60] or "Consulta de tomate"

        with closing(self._connect()) as conexion:
            with conexion:
                if conversation_id is not None:
                    fila = conexion.execute(
                        "SELECT * FROM conversations WHERE id = ? AND username = ?",
                        (conversation_id, usuario),
                    ).fetchone()
                    if fila is not None:
                        return self._fila_a_dict(fila)

                cursor = conexion.execute(
                    """
                    INSERT INTO conversations (
                        username, title, active_intent, crop, confidence,
                        needs_triage, answered_triage_json, collected_facts_json,
                        created_at, updated_at
                    ) VALUES (?, ?, NULL, 'auto', NULL, 0, '[]', '{}', ?, ?)
                    """,
                    (usuario, titulo, ahora, ahora),
                )
                fila = conexion.execute(
                    "SELECT * FROM conversations WHERE id = ?",
                    (cursor.lastrowid,),
                ).fetchone()
                return self._fila_a_dict(fila)

    def get_conversation(self, username: str, conversation_id: int) -> dict | None:
        usuario = _limpiar_usuario(username)
        with closing(self._connect()) as conexion:
            fila = conexion.execute(
                "SELECT * FROM conversations WHERE id = ? AND username = ?",
                (conversation_id, usuario),
            ).fetchone()
        return self._fila_a_dict(fila) if fila else None

    def list_conversations(self, username: str, limit: int = 25) -> list[dict]:
        usuario = _limpiar_usuario(username)
        with closing(self._connect()) as conexion:
            filas = conexion.execute(
                """
                SELECT * FROM conversations
                WHERE username = ?
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (usuario, limit),
            ).fetchall()
        return [self._fila_a_dict(f) for f in filas]

    def get_messages(
        self, username: str, conversation_id: int, limit: int = 12
    ) -> list[dict]:
        usuario = _limpiar_usuario(username)
        with closing(self._connect()) as conexion:
            dueno = conexion.execute(
                "SELECT id FROM conversations WHERE id = ? AND username = ?",
                (conversation_id, usuario),
            ).fetchone()
            if dueno is None:
                return []
            filas = conexion.execute(
                """
                SELECT id, role, content, intent, citation, created_at
                FROM conversation_messages
                WHERE conversation_id = ? AND username = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, usuario, limit),
            ).fetchall()
        return [dict(f) for f in reversed(filas)]

    def append_message(
        self,
        username: str,
        conversation_id: int,
        role: str,
        content: str,
        intent: str | None = None,
        citation: str | None = None,
    ) -> None:
        usuario = _limpiar_usuario(username)
        intencion = _limpiar_intencion(intent)
        ahora = _fecha_actual()
        with closing(self._connect()) as conexion:
            with conexion:
                dueno = conexion.execute(
                    "SELECT id FROM conversations WHERE id = ? AND username = ?",
                    (conversation_id, usuario),
                ).fetchone()
                if dueno is None:
                    return
                conexion.execute(
                    """
                    INSERT INTO conversation_messages (
                        conversation_id, username, role, content, intent, citation, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (conversation_id, usuario, role, content, intencion, citation, ahora),
                )
                conexion.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ? AND username = ?",
                    (ahora, conversation_id, usuario),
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
        usuario = _limpiar_usuario(username)
        intencion = _limpiar_intencion(active_intent)
        cultivo = _limpiar_cultivo(crop)
        ahora = _fecha_actual()
        respondidas = [str(x) for x in (answered_questions or []) if str(x).strip()]
        datos = facts if isinstance(facts, dict) else {}

        with closing(self._connect()) as conexion:
            with conexion:
                partes = []
                parametros: list = []

                if title:
                    partes.append("title = ?")
                    parametros.append(title[:60])

                partes.append("active_intent = ?")
                parametros.append(intencion)

                if cultivo is not None:
                    partes.append("crop = ?")
                    parametros.append(cultivo)

                if needs_triage is not None:
                    partes.append("needs_triage = ?")
                    parametros.append(1 if needs_triage else 0)

                partes.extend(
                    [
                        "confidence = ?",
                        "answered_triage_json = ?",
                        "collected_facts_json = ?",
                        "updated_at = ?",
                    ]
                )
                parametros.extend(
                    [
                        confidence,
                        json.dumps(respondidas[-30:], ensure_ascii=False),
                        json.dumps(datos, ensure_ascii=False),
                        ahora,
                        conversation_id,
                        usuario,
                    ]
                )

                sql = f"UPDATE conversations SET {', '.join(partes)} WHERE id = ? AND username = ?"
                conexion.execute(sql, parametros)

    @staticmethod
    def is_followup(message: str) -> bool:
        texto = (message or "").strip().lower()
        if len(texto.split()) <= 6:
            return True
        return any(frase in texto for frase in FRASES_SEGUIMIENTO)

    @staticmethod
    def _fila_a_dict(fila: sqlite3.Row) -> dict:
        datos = dict(fila)
        datos["crop"] = _limpiar_cultivo(datos.get("crop")) or "auto"
        datos["needs_triage"] = bool(datos.get("needs_triage", 0))
        datos["answered_triage"] = _leer_json_seguro(
            datos.pop("answered_triage_json", None), []
        )
        datos["collected_facts"] = _leer_json_seguro(
            datos.pop("collected_facts_json", None), {}
        )
        return datos


def rename_conversation(conn, username: str, conv_id: int, title: str) -> bool:
    limpio = (title or "").strip()[:120]
    usuario = _limpiar_usuario(username)
    if not limpio or not usuario:
        return False
    cursor = conn.execute(
        """
        UPDATE conversations
        SET title = ?, updated_at = ?
        WHERE id = ? AND username = ?
        """,
        (limpio, _fecha_actual(), conv_id, usuario),
    )
    conn.commit()
    return cursor.rowcount > 0


def delete_conversation(conn, username: str, conv_id: int) -> bool:
    usuario = _limpiar_usuario(username)
    if not usuario:
        return False
    cursor = conn.execute(
        "DELETE FROM conversations WHERE id = ? AND username = ?",
        (conv_id, usuario),
    )
    conn.commit()
    return cursor.rowcount > 0
