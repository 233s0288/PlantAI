import re

from src.conversation.text_utils import strip_accents
from src.triage.recommendations import get_recommendation


def chile_symptom_guidance(msg_low: str) -> tuple[str | None, str | None]:
    norm = strip_accents(msg_low)
    if any(
        k in norm
        for k in (
            "insecto",
            "bicho",
            "plaga",
            "mosquita",
            "mosca",
            "pulgon",
            "trips",
            "arana",
            "gusano",
            "picudo",
            "bolita",
        )
    ):
        return (
            "En **chile**, cuando hay manchas o bolitas conviene ubicar el grupo antes de aplicar:\n"
            "- **Mosca blanca** (`chile_mosca_blanca`): insectos blancos pequeños en el envés que vuelan al mover la planta.\n"
            "- **Pulgones** (`chile_pulgones`): colonias en brotes tiernos, a veces con melaza pegajosa.\n"
            "- **Trips** (`chile_trips`): insectos muy delgados y rápidos; raspan hojas o deforman brotes.\n"
            "- **Araña roja** (`chile_arana_roja`): ácaros diminutos con punteado claro o telaraña fina.\n"
            "- **Antracnosis** (`chile_antracnosis`): si las lesiones hundidas o masas aparecen en frutos.\n\n"
            "**Siguiente paso:** indícame si las bolitas se caen al tocarlas, si están en el envés o si hay daño en fruto, o sube una foto en `/diagnose`.",
            "¿Las bolitas cafés se caen o se desprenden al tocarlas, y están en hojas o frutos?",
        )
    if any(k in norm for k in ("seco", "seca", "marchit", "triste", "caida")):
        return (
            "En **chile**, si la planta se seca o marchita conviene descartar raíz, cuello y patógenos vasculares:\n"
            "- **Verticillium** (`chile_verticillium`): marchitez progresiva o en un lado del tallo.\n"
            "- **Nemátodos** (`chile_nematodos_meloidogyne`): plantas débiles con agallas o nódulos en raíz.\n"
            "- **Humedad / cuello**: revisar si hay pudrición en la base o sustrato encharcado/seco.\n\n"
            "**Siguiente paso:** revisa si el tallo está oscurecido por dentro o si la raíz tiene nódulos.",
            "¿La marchitez es en toda la planta o por ramas, y cómo se ve la base del tallo o la raíz?",
        )
    return None, None


def extract_chile_management_sections(body: str) -> list[str]:
    if not body:
        return []
    headings = (
        "Tratamiento biológico",
        "Tratamiento físico",
        "Tratamiento químico",
        "Manejo",
    )
    sections: list[str] = []
    for heading in headings:
        pattern = (
            rf"(?im)^[\s\-*]*\*\*{re.escape(heading)}:\*\*\s*(.+?)"
            r"(?=^\s*[-*]?\s*\*\*[^*]+:\*\*|\Z)"
        )
        match = re.search(pattern, body, flags=re.S | re.M)
        if match:
            text = re.sub(r"\s+", " ", match.group(1)).strip()
            if text:
                sections.append(f"**{heading}:** {text}")
    return sections


def extract_structured_sections(body: str) -> dict[str, str]:
    """Extrae campos clave y pasos de manejo escalonado desde el cuerpo del .md."""
    keys = (
        "Localización",
        "Síntomas y signos",
        "Diagnóstico diferencial",
        "Condiciones predisponentes",
        "Saneamiento inmediato",
        "Ambiente y cultivo",
        "Alternativas preventivas / biológicas",
        "Respaldo químico y rotación",
        "Cuándo escalar",
    )
    out: dict[str, str] = {}
    if not body:
        return out

    for key in keys:
        pattern = (
            rf"(?im)^\s*[-*]*\s*\*\*{re.escape(key)}:\*\*\s*(.+?)"
            r"(?=\n\s*[-*]*\s*\*\*[A-ZÁÉÍÓÚÑ][^:\n]*:\*\*|\n###|\Z)"
        )
        m = re.search(pattern, body, flags=re.S | re.M)
        if m:
            out[key] = re.sub(r"\s+", " ", m.group(1)).strip()
    return out


def build_chemicals_compact(
    disease_id: str, crop: str | None = None, is_chile: bool = False
) -> str:
    rec = get_recommendation(disease_id, crop=crop) or {}
    chemicals = rec.get("chemical_options") or []
    if not chemicals:
        return ""
    phi_col = "IS" if is_chile else "TC"
    rows = [
        f"| Producto | Dosis / 100 L | {phi_col} | Modo |",
        "| --- | --- | --- | --- |",
    ]
    for opt in chemicals:
        phi = opt.get("phi_days")
        val = f"{phi} d" if phi is not None else "—"
        rows.append(
            f"| {opt.get('product', '')} | {opt.get('dose_per_100l', '')} | {val} | {opt.get('mode', '')} |"
        )
    return "\n".join(rows)


def already_showed_full_doc(history: list[dict], intent: str, label_es: str) -> bool:
    for m in history or []:
        if m.get("role") != "assistant":
            continue
        content = m.get("content") or ""
        msg_intent = (m.get("intent") or "").strip()
        if msg_intent == intent and (
            "Localización" in content or "Síntomas y signos" in content
        ):
            return True
        if (
            intent != "consulta_general"
            and label_es.lower() in content.lower()
            and len(content) > 500
        ):
            return True
    return False
