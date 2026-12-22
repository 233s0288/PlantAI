from functools import lru_cache
import json
from pathlib import Path

DEFAULT_RECOMMENDATIONS_PATH = Path("data/tomato_recommendations.jsonl")

ALIASES: dict[str, str] = {
    "2_4d": "fitotoxicidad_24d",
    "24d": "fitotoxicidad_24d",
    "fusarium": "marchitez_por_fusarium",
    "verticillium": "marchitez_por_verticillium",
    "tizon_tardio_del_tomate": "tizon_tardio",
    "tizon_temprano_del_tomate": "tizon_temprano",
}


def normalize_disease_id(disease_id: str) -> str:
    key = (disease_id or "").strip().lower()
    return ALIASES.get(key, key)


@lru_cache(maxsize=4)
def _load_catalog_cached(path_str: str, mtime_ns: int) -> dict[str, dict]:
    path = Path(path_str)
    if not path.exists():
        return {}
    catalog: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            item = json.loads(raw)
            item_id = normalize_disease_id(item.get("id") or "")
            if item_id:
                catalog[item_id] = item
    return catalog


def get_recommendation(
    disease_id: str,
    path: Path = DEFAULT_RECOMMENDATIONS_PATH,
) -> dict | None:
    """Devuelve el registro de recomendaciones para un disease_id (intent) o None."""
    key = normalize_disease_id(disease_id)
    if not key or not path.exists():
        return None
    catalog = _load_catalog_cached(str(path.resolve()), path.stat().st_mtime_ns)
    return catalog.get(key)


def format_recommendation_markdown(
    disease_id: str,
    path: Path = DEFAULT_RECOMMENDATIONS_PATH,
) -> str:
    """Formatea manejo cultural, opciones referenciales y nota de seguridad para el chat."""
    rec = get_recommendation(disease_id, path=path)
    if not rec:
        return ""

    lines: list[str] = []

    cultural = rec.get("cultural_actions") or []
    if cultural:
        lines.append("- **Manejo cultural/preventivo:** " + " ".join(cultural))

    chemicals = rec.get("chemical_options") or []
    if chemicals:
        formatted_opts = []
        for opt in chemicals:
            product = opt.get("product", "")
            dose = opt.get("dose_per_100l", "")
            phi = opt.get("phi_days")
            mode = opt.get("mode", "")
            extra = [
                part
                for part in (dose, f"TC {phi} d" if phi is not None else "", mode)
                if part
            ]
            suffix = f" ({', '.join(extra)})" if extra else ""
            formatted_opts.append(f"{product}{suffix}")
        lines.append(
            "- **Opciones referenciales (INTA):** " + "; ".join(formatted_opts) + "."
        )
    else:
        lines.append(
            "- **Opciones referenciales (INTA):** sin control químico recomendado en el cuadro."
        )

    source = rec.get("source")
    safety = rec.get("safety_note")
    if source:
        lines.append(f"- **Fuente:** {source}.")
    if safety:
        lines.append(f"- **Seguridad:** {safety}")

    return "\n".join(lines)
