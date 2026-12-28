from functools import lru_cache
import json
from pathlib import Path

RUTA_TOMATE = Path("data/tomato_recommendations.jsonl")
RUTA_CHILE = Path("data/chili_recommendations.jsonl")

ALIAS_ENFERMEDADES: dict[str, str] = {
    "2_4d": "fitotoxicidad_24d",
    "24d": "fitotoxicidad_24d",
    "fusarium": "marchitez_por_fusarium",
    "verticillium": "marchitez_por_verticillium",
    "tizon_tardio_del_tomate": "tizon_tardio",
    "tizon_temprano_del_tomate": "tizon_temprano",
}


def normalize_disease_id(disease_id: str) -> str:
    clave = (disease_id or "").strip().lower()
    return ALIAS_ENFERMEDADES.get(clave, clave)


@lru_cache(maxsize=8)
def _cargar_catalogo(ruta_texto: str, fecha_mod: int) -> dict[str, dict]:
    ruta = Path(ruta_texto)
    if not ruta.exists():
        return {}
    catalogo: dict[str, dict] = {}
    with ruta.open("r", encoding="utf-8") as archivo:
        for linea in archivo:
            limpia = linea.strip()
            if not limpia:
                continue
            item = json.loads(limpia)
            id_item = normalize_disease_id(item.get("id") or "")
            if id_item:
                catalogo[id_item] = item
    return catalogo


def _elegir_ruta(
    id_enfermedad: str, cultivo: str | None = None, ruta: Path | None = None
) -> Path:
    if ruta is not None:
        return ruta
    cultivo_limpio = (cultivo or "").strip().lower()
    if cultivo_limpio == "chile" or id_enfermedad.startswith("chile_"):
        return RUTA_CHILE
    return RUTA_TOMATE


def get_recommendation(
    disease_id: str, path: Path | None = None, crop: str | None = None
) -> dict | None:
    # Busca la recomendacion para una enfermedad de tomate o chile
    clave = normalize_disease_id(disease_id)
    if not clave:
        return None

    ruta_objetivo = _elegir_ruta(clave, cultivo=crop, ruta=path)
    if ruta_objetivo.exists():
        catalogo = _cargar_catalogo(
            str(ruta_objetivo.resolve()), ruta_objetivo.stat().st_mtime_ns
        )
        encontrado = catalogo.get(clave)
        if encontrado:
            return encontrado

    if path is None and (crop or "").strip().lower() not in ("chile", "tomate"):
        otra_ruta = RUTA_TOMATE if ruta_objetivo == RUTA_CHILE else RUTA_CHILE
        if otra_ruta.exists():
            otro_catalogo = _cargar_catalogo(
                str(otra_ruta.resolve()), otra_ruta.stat().st_mtime_ns
            )
            return otro_catalogo.get(clave)

    return None


def format_recommendation_markdown(
    disease_id: str, path: Path | None = None, crop: str | None = None
) -> str:
    # Da formato en Markdown a las medidas culturales, quimicos y nota de seguridad
    clave = normalize_disease_id(disease_id)
    rec = get_recommendation(clave, path=path, crop=crop)
    if not rec:
        return ""

    es_chile = (crop or "").strip().lower() == "chile" or clave.startswith("chile_")
    nombre_fuente = "COFEPRIS / INIFAP" if es_chile else "INTA"
    etiqueta_carencia = "IS" if es_chile else "TC"

    lineas: list[str] = []

    cultural = rec.get("cultural_actions") or []
    if cultural:
        lineas.append("- **Manejo cultural/preventivo:** " + " ".join(cultural))

    quimicos = rec.get("chemical_options") or []
    if quimicos:
        opciones = []
        for op in quimicos:
            producto = op.get("product", "")
            dosis = op.get("dose_per_100l", "")
            dias = op.get("phi_days")
            modo = op.get("mode", "")
            extras = [
                parte
                for parte in (
                    dosis,
                    f"{etiqueta_carencia} {dias} d" if dias is not None else "",
                    modo,
                )
                if parte
            ]
            detalle = f" ({', '.join(extras)})" if extras else ""
            opciones.append(f"{producto}{detalle}")
        lineas.append(
            f"- **Opciones referenciales ({nombre_fuente}):** "
            + "; ".join(opciones)
            + "."
        )
    else:
        lineas.append(
            f"- **Opciones referenciales ({nombre_fuente}):** sin control quimico recomendado en el cuadro."
        )

    fuente = rec.get("source")
    seguridad = rec.get("safety_note")
    if fuente:
        lineas.append(f"- **Fuente:** {fuente}.")
    if seguridad:
        lineas.append(f"- **Seguridad:** {seguridad}")

    return "\n".join(lineas)
