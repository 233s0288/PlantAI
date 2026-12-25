import re

from src.conversation.constants import SYNONYM_MAP
from src.conversation.text_utils import normalize_crop_name, strip_accents
from src.triage.rag import KB_DIR, get_doc_by_id, parse_md
from src.triage.recommendations import get_recommendation

_ALIAS_CACHE: list[tuple[str, str, str]] | None = None


def clear_alias_cache() -> None:
    """Limpia el caché de alias tras recargar la base de conocimiento."""
    global _ALIAS_CACHE
    _ALIAS_CACHE = None


def load_disease_aliases() -> list[tuple[str, str, str]]:
    """Devuelve lista de (doc_id, crop, alias_normalizado) ordenada de más largo a más corto."""
    global _ALIAS_CACHE
    if _ALIAS_CACHE is not None:
        return _ALIAS_CACHE

    entries: list[tuple[str, str, str]] = []
    if KB_DIR.exists():
        for path in KB_DIR.rglob("*.md"):
            doc = parse_md(path)
            doc_id = (doc.get("id") or "").strip()
            if not doc_id or doc_id == "consulta_general":
                continue
            crop = normalize_crop_name(doc.get("crop"))
            disease = str(doc.get("disease") or "").strip()

            aliases = {
                strip_accents(disease),
                strip_accents(doc_id.replace("_", " ")),
            }
            if doc_id.startswith("chile_"):
                aliases.add(strip_accents(doc_id[len("chile_") :].replace("_", " ")))

            for alias in aliases:
                if len(alias) >= 4:
                    entries.append((doc_id, crop, alias))

    entries.sort(key=lambda item: len(item[2]), reverse=True)
    _ALIAS_CACHE = entries
    return _ALIAS_CACHE


def match_explicit_disease(
    msg_clean: str, active_crop: str | None = None
) -> str | None:
    """Detecta si el usuario nombra explícitamente una ficha (ej. 'es tizon temprano')."""
    norm_msg = strip_accents(msg_clean)
    if not norm_msg:
        return None

    mentioned_crop = None
    if re.search(r"\b(jitomate|tomate)\b", norm_msg):
        mentioned_crop = "tomate"
    elif re.search(r"\b(chile|aji)\b", norm_msg):
        mentioned_crop = "chile"

    effective_crop = mentioned_crop or normalize_crop_name(active_crop)

    for (crop_key, term), target_id in SYNONYM_MAP.items():
        norm_term = strip_accents(term)
        if effective_crop == crop_key and re.search(
            rf"\b{re.escape(norm_term)}\b", norm_msg
        ):
            return target_id

    candidates = []
    for doc_id, crop, alias in load_disease_aliases():
        if re.search(rf"\b{re.escape(alias)}\b", norm_msg):
            if mentioned_crop and crop and crop != mentioned_crop:
                continue
            score = 2 if (effective_crop and crop == effective_crop) else 1
            candidates.append((score, len(alias), doc_id))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def humanize_intent_id(intent: str) -> str:
    clean = (intent or "").strip()
    if clean.startswith("chile_"):
        clean = clean[len("chile_") :]
    return clean.replace("_", " ")


def resolve_disease_label(
    intent: str, doc: dict | None = None, crop: str | None = None
) -> str:
    doc = doc if doc is not None else (get_doc_by_id(intent) or {})
    if doc.get("disease"):
        return str(doc["disease"]).strip()
    rec = get_recommendation(intent, crop=crop) or {}
    if rec.get("disease"):
        return str(rec["disease"]).strip()
    return humanize_intent_id(intent)
