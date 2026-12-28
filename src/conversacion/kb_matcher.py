import re

from src.conversacion.constants import SYNONYM_MAP
from src.conversacion.text_utils import normalize_crop_name, strip_accents
from src.triaje.rag import KB_DIR, get_doc_by_id, parse_md
from src.triaje.recommendations import get_recommendation

_CACHE_ALIAS: list[tuple[str, str, str]] | None = None


def clear_alias_cache() -> None:
    # Limpia la lista de nombres guardados en memoria
    global _CACHE_ALIAS
    _CACHE_ALIAS = None


def load_disease_aliases() -> list[tuple[str, str, str]]:
    # Carga nombres alternativos de cada enfermedad desde las fichas .md
    global _CACHE_ALIAS
    if _CACHE_ALIAS is not None:
        return _CACHE_ALIAS

    entradas: list[tuple[str, str, str]] = []
    if KB_DIR.exists():
        for ruta in KB_DIR.rglob("*.md"):
            ficha = parse_md(ruta)
            id_ficha = (ficha.get("id") or "").strip()
            if not id_ficha or id_ficha == "consulta_general":
                continue
            cultivo = normalize_crop_name(ficha.get("crop"))
            nombre = str(ficha.get("disease") or "").strip()

            nombres = {
                strip_accents(nombre),
                strip_accents(id_ficha.replace("_", " ")),
            }
            if id_ficha.startswith("chile_"):
                nombres.add(strip_accents(id_ficha[len("chile_") :].replace("_", " ")))

            for alias in nombres:
                if len(alias) >= 4:
                    entradas.append((id_ficha, cultivo, alias))

    entradas.sort(key=lambda item: len(item[2]), reverse=True)
    _CACHE_ALIAS = entradas
    return _CACHE_ALIAS


def match_explicit_disease(
    mensaje_limpio: str, cultivo_activo: str | None = None
) -> str | None:
    # Revisa si el usuario escribio directamente el nombre de una enfermedad
    texto = strip_accents(mensaje_limpio)
    if not texto:
        return None

    cultivo_mencionado = None
    if re.search(r"\b(jitomate|tomate)\b", texto):
        cultivo_mencionado = "tomate"
    elif re.search(r"\b(chile|aji)\b", texto):
        cultivo_mencionado = "chile"

    cultivo_efectivo = cultivo_mencionado or normalize_crop_name(cultivo_activo)

    for (llave_cultivo, termino), id_destino in SYNONYM_MAP.items():
        termino_norm = strip_accents(termino)
        if cultivo_efectivo == llave_cultivo and re.search(
            rf"\b{re.escape(termino_norm)}\b", texto
        ):
            return id_destino

    candidatos = []
    for id_ficha, cultivo, alias in load_disease_aliases():
        if re.search(rf"\b{re.escape(alias)}\b", texto):
            if cultivo_mencionado and cultivo and cultivo != cultivo_mencionado:
                continue
            puntaje = 2 if (cultivo_efectivo and cultivo == cultivo_efectivo) else 1
            candidatos.append((puntaje, len(alias), id_ficha))

    if not candidatos:
        return None
    candidatos.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidatos[0][2]


def humanize_intent_id(intencion: str) -> str:
    limpio = (intencion or "").strip()
    if limpio.startswith("chile_"):
        limpio = limpio[len("chile_") :]
    return limpio.replace("_", " ")


def resolve_disease_label(
    intencion: str, doc: dict | None = None, crop: str | None = None
) -> str:
    ficha = doc if doc is not None else (get_doc_by_id(intencion) or {})
    if ficha.get("disease"):
        return str(ficha["disease"]).strip()
    rec = get_recommendation(intencion, crop=crop) or {}
    if rec.get("disease"):
        return str(rec["disease"]).strip()
    return humanize_intent_id(intencion)
