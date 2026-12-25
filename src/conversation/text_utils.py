import re
import unicodedata

from src.conversation.constants import (
    CROP_PIVOT_PATTERNS,
    OFFTOPIC_PATTERNS,
    RESET_PATTERNS,
    THANKS_MESSAGES,
)


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower().strip()


def normalize_crop_name(value: str | None) -> str:
    raw = strip_accents(value or "")
    if raw == "jitomate":
        return "tomate"
    if raw in ("aji", "ají"):
        return "chile"
    if raw in ("auto", "detectar auto", "sin definir", "none"):
        return ""
    if raw in ("chile", "tomate"):
        return raw
    return raw


def extract_facts(message: str, current_facts: dict | None = None) -> dict:
    facts = dict(current_facts or {})
    low = strip_accents(message or "")

    if re.search(r"\b(jitomate|tomate)\b", low):
        facts["cultivo"] = "tomate"
    elif re.search(r"\b(chile|aji)\b", low):
        facts["cultivo"] = "chile"

    if any(k in low for k in ("hojas bajas", "hojas inferiores", "de abajo", "abajo")):
        facts["posicion"] = "hojas inferiores"
    elif any(k in low for k in ("brotes nuevos", "brotes", "arriba", "superiores")):
        facts["posicion"] = "brotes superiores"

    if any(k in low for k in ("anillos", "circulos", "diana")):
        facts["patron"] = "anillos concéntricos"
    elif any(k in low for k in ("polvo blanco", "cenicilla")):
        facts["patron"] = "polvo blanquecino"
    elif any(k in low for k in ("enrollad", "crespa", "achaparrad")):
        facts["patron"] = "enrollamiento o deformación"
    elif any(k in low for k in ("hojas amarill", "amarillamiento", "amarillas")):
        facts.setdefault("patron", "amarillamiento foliar")
    elif any(
        k in low for k in ("bolitas cafe", "bolitas cafes", "puntos cafe", "manchas")
    ):
        facts.setdefault("patron", "manchas o estructuras cafés")

    if any(k in low for k in ("tallo", "vascular", "oscuro al cortar", "oscurecido")):
        facts["tallo"] = "posible afectación vascular"

    if any(
        k in low
        for k in ("lluvia", "riego excesivo", "mucha humedad", "rocio", "mojad")
    ):
        facts["humedad"] = "alta o frecuente"

    return facts


def is_thanks_message(msg_clean: str) -> bool:
    norm = strip_accents(msg_clean)
    if norm in {strip_accents(m) for m in THANKS_MESSAGES}:
        return True
    tokens = set(re.findall(r"[a-zñ]+", norm))
    return (
        bool(tokens)
        and tokens.issubset(
            {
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
        )
        and len(tokens) <= 5
    )


def detect_crop_pivot(msg_low: str) -> str | None:
    norm = strip_accents(msg_low)
    if any(strip_accents(p) in norm for p in RESET_PATTERNS):
        return "__reset__"
    for pat in CROP_PIVOT_PATTERNS:
        m = re.search(pat, norm)
        if m:
            groups = [g for g in m.groups() if g]
            crop = groups[-1] if groups else ""
            if crop in ("chile", "aji"):
                return "chile"
            if crop in ("tomate", "jitomate"):
                return "tomate"
            return "__reset__"
    if re.search(r"\b(chile|aji)\b", norm) and any(
        w in norm for w in ("hablar", "ver", "revisar", "consultar", "diagnostico")
    ):
        return "chile"
    return None


def is_offtopic(msg_low: str) -> bool:
    norm = strip_accents(msg_low)
    agri_hints = (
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
    return any(strip_accents(p) in norm for p in OFFTOPIC_PATTERNS) and not any(
        h in norm for h in agri_hints
    )
