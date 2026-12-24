from functools import lru_cache
import json
from pathlib import Path

DEFAULT_RECOMMENDATIONS_PATH = Path("data/tomato_recommendations.jsonl")
DEFAULT_CHILI_RECOMMENDATIONS_PATH = Path("data/chili_recommendations.jsonl")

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


@lru_cache(maxsize=8)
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


def _resolve_path(
    disease_id: str,
    crop: str | None = None,
    path: Path | None = None,
) -> Path:
    if path is not None:
        return path
    crop_norm = (crop or "").strip().lower()
    if crop_norm == "chile" or disease_id.startswith("chile_"):
        return DEFAULT_CHILI_RECOMMENDATIONS_PATH
    return DEFAULT_RECOMMENDATIONS_PATH


def get_recommendation(
    disease_id: str,
    path: Path | None = None,
    crop: str | None = None,
) -> dict | None:
    """Devuelve el registro de recomendaciones para un disease_id (intent) o None."""
    key = normalize_disease_id(disease_id)
    if not key:
        return None

    target_path = _resolve_path(key, crop=crop, path=path)
    if target_path.exists():
        catalog = _load_catalog_cached(
            str(target_path.resolve()), target_path.stat().st_mtime_ns
        )
        found = catalog.get(key)
        if found:
            return found

    # Fallback si crop es "auto" o None y no se pasó path explícito
    if path is None and (crop or "").strip().lower() not in ("chile", "tomate"):
        other_path = (
            DEFAULT_TOMATO_PATH
            if target_path == DEFAULT_CHILI_RECOMMENDATIONS_PATH
            else DEFAULT_CHILI_RECOMMENDATIONS_PATH
        )
        if other_path.exists():
            other_catalog = _load_catalog_cached(
                str(other_path.resolve()), other_path.stat().st_mtime_ns
            )
            return other_catalog.get(key)

    return None


DEFAULT_TOMATO_PATH = DEFAULT_RECOMMENDATIONS_PATH


def format_recommendation_markdown(
    disease_id: str,
    path: Path | None = None,
    crop: str | None = None,
) -> str:
    """Formatea manejo cultural, opciones referenciales y nota de seguridad para el chat."""
    key = normalize_disease_id(disease_id)
    rec = get_recommendation(key, path=path, crop=crop)
    if not rec:
        return ""

    is_chile = (crop or "").strip().lower() == "chile" or key.startswith("chile_")
    label_fuente = "COFEPRIS / INIFAP" if is_chile else "INTA"
    phi_label = "IS" if is_chile else "TC"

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
                for part in (
                    dose,
                    f"{phi_label} {phi} d" if phi is not None else "",
                    mode,
                )
                if part
            ]
            suffix = f" ({', '.join(extra)})" if extra else ""
            formatted_opts.append(f"{product}{suffix}")
        lines.append(
            f"- **Opciones referenciales ({label_fuente}):** "
            + "; ".join(formatted_opts)
            + "."
        )
    else:
        lines.append(
            f"- **Opciones referenciales ({label_fuente}):** sin control químico recomendado en el cuadro."
        )

    source = rec.get("source")
    safety = rec.get("safety_note")
    if source:
        lines.append(f"- **Fuente:** {source}.")
    if safety:
        lines.append(f"- **Seguridad:** {safety}")

    return "\n".join(lines)