import re
import unicodedata

from src.conversacion.constants import (
    CROP_PIVOT_PATTERNS,
    OFFTOPIC_PATTERNS,
    RESET_PATTERNS,
    THANKS_MESSAGES,
)


def strip_accents(texto: str) -> str:
    # Quita acentos y pasa a minusculas para comparar mas facil
    descompuesto = unicodedata.normalize("NFKD", texto or "")
    return "".join(c for c in descompuesto if not unicodedata.combining(c)).lower().strip()


def normalize_crop_name(valor: str | None) -> str:
    limpio = strip_accents(valor or "")
    if limpio == "jitomate":
        return "tomate"
    if limpio in ("aji", "ají"):
        return "chile"
    if limpio in ("auto", "detectar auto", "sin definir", "none"):
        return ""
    if limpio in ("chile", "tomate"):
        return limpio
    return limpio


def extract_facts(mensaje: str, datos_actuales: dict | None = None) -> dict:
    # Saca pistas simples del texto del usuario (cultivo, zona, patron, humedad)
    datos = dict(datos_actuales or {})
    texto = strip_accents(mensaje or "")

    if re.search(r"\b(jitomate|tomate)\b", texto):
        datos["cultivo"] = "tomate"
    elif re.search(r"\b(chile|aji)\b", texto):
        datos["cultivo"] = "chile"

    if any(p in texto for p in ("hojas bajas", "hojas inferiores", "de abajo", "abajo")):
        datos["posicion"] = "hojas inferiores"
    elif any(p in texto for p in ("brotes nuevos", "brotes", "arriba", "superiores")):
        datos["posicion"] = "brotes superiores"

    if any(p in texto for p in ("anillos", "circulos", "diana")):
        datos["patron"] = "anillos concentricos"
    elif any(p in texto for p in ("polvo blanco", "cenicilla")):
        datos["patron"] = "polvo blanquecino"
    elif any(p in texto for p in ("enrollad", "crespa", "achaparrad")):
        datos["patron"] = "enrollamiento o deformacion"
    elif any(p in texto for p in ("hojas amarill", "amarillamiento", "amarillas")):
        datos.setdefault("patron", "amarillamiento foliar")
    elif any(
        p in texto for p in ("bolitas cafe", "bolitas cafes", "puntos cafe", "manchas")
    ):
        datos.setdefault("patron", "manchas o estructuras cafes")

    if any(p in texto for p in ("tallo", "vascular", "oscuro al cortar", "oscurecido")):
        datos["tallo"] = "posible afectacion vascular"

    if any(
        p in texto
        for p in ("lluvia", "riego excesivo", "mucha humedad", "rocio", "mojad")
    ):
        datos["humedad"] = "alta o frecuente"

    return datos


def is_thanks_message(mensaje_limpio: str) -> bool:
    normalizado = strip_accents(mensaje_limpio)
    if normalizado in {strip_accents(m) for m in THANKS_MESSAGES}:
        return True
    palabras = set(re.findall(r"[a-zñ]+", normalizado))
    cierre = {
        "ok",
        "okey",
        "okay",
        "gracias",
        "muchas",
        "mil",
        "ya",
        "quedo",
        "listo",
        "va",
        "bien",
        "jaja",
        "jajaja",
    }
    return bool(palabras) and palabras.issubset(cierre) and len(palabras) <= 5


def detect_crop_pivot(mensaje_minusculas: str) -> str | None:
    normalizado = strip_accents(mensaje_minusculas)
    if any(strip_accents(p) in normalizado for p in RESET_PATTERNS):
        return "__reset__"
    for patron in CROP_PIVOT_PATTERNS:
        coincidencia = re.search(patron, normalizado)
        if coincidencia:
            grupos = [g for g in coincidencia.groups() if g]
            cultivo = grupos[-1] if grupos else ""
            if cultivo in ("chile", "aji"):
                return "chile"
            if cultivo in ("tomate", "jitomate"):
                return "tomate"
            return "__reset__"
    if re.search(r"\b(chile|aji)\b", normalizado) and any(
        p in normalizado for p in ("hablar", "ver", "revisar", "consultar", "diagnostico")
    ):
        return "chile"
    return None


def is_offtopic(mensaje_minusculas: str) -> bool:
    normalizado = strip_accents(mensaje_minusculas)
    pistas_campo = (
        "hoja",
        "tallo",
        "fruto",
        "raiz",
        "riego",
        "plaga",
        "hongo",
        "virus",
        "dosis",
        "tizon",
        "chile",
        "tomate",
    )
    return any(strip_accents(p) in normalizado for p in OFFTOPIC_PATTERNS) and not any(
        pista in normalizado for pista in pistas_campo
    )
