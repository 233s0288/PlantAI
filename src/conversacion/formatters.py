import re

from src.conversacion.text_utils import strip_accents
from src.triaje.recommendations import get_recommendation


def chile_symptom_guidance(mensaje_minusculas: str) -> tuple[str | None, str | None]:
    texto = strip_accents(mensaje_minusculas)
    if any(
        p in texto
        for p in (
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
            "- **Mosca blanca** (`chile_mosca_blanca`): insectos blancos pequenos en el enves que vuelan al mover la planta.\n"
            "- **Pulgones** (`chile_pulgones`): colonias en brotes tiernos, a veces con melaza pegajosa.\n"
            "- **Trips** (`chile_trips`): insectos muy delgados y rapidos; raspan hojas o deforman brotes.\n"
            "- **Arana roja** (`chile_arana_roja`): acaros diminutos con punteado claro o telarana fina.\n"
            "- **Antracnosis** (`chile_antracnosis`): si las lesiones hundidas o masas aparecen en frutos.\n\n"
            "**Siguiente paso:** indicame si las bolitas se caen al tocarlas, si estan en el enves o si hay dano en fruto, o sube una foto en `/diagnose`.",
            "Las bolitas cafes se caen o se desprenden al tocarlas, y estan en hojas o frutos?",
        )
    if any(p in texto for p in ("seco", "seca", "marchit", "triste", "caida")):
        return (
            "En **chile**, si la planta se seca o marchita conviene descartar raiz, cuello y patogenos vasculares:\n"
            "- **Verticillium** (`chile_verticillium`): marchitez progresiva o en un lado del tallo.\n"
            "- **Nematodos** (`chile_nematodos_meloidogyne`): plantas debiles con agallas o nodulos en raiz.\n"
            "- **Humedad / cuello**: revisar si hay pudricion en la base o sustrato encharcado/seco.\n\n"
            "**Siguiente paso:** revisa si el tallo esta oscurecido por dentro o si la raiz tiene nodulos.",
            "La marchitez es en toda la planta o por ramas, y como se ve la base del tallo o la raiz?",
        )
    return None, None


def extract_chile_management_sections(cuerpo: str) -> list[str]:
    if not cuerpo:
        return []
    titulos = (
        "Tratamiento biológico",
        "Tratamiento físico",
        "Tratamiento químico",
        "Manejo",
    )
    secciones: list[str] = []
    for titulo in titulos:
        patron = (
            rf"(?im)^[\s\-*]*\*\*{re.escape(titulo)}:\*\*\s*(.+?)"
            r"(?=^\s*[-*]?\s*\*\*[^*]+:\*\*|\Z)"
        )
        coincidencia = re.search(patron, cuerpo, flags=re.S | re.M)
        if coincidencia:
            texto = re.sub(r"\s+", " ", coincidencia.group(1)).strip()
            if texto:
                secciones.append(f"**{titulo}:** {texto}")
    return secciones


def extract_structured_sections(cuerpo: str) -> dict[str, str]:
    # Saca las secciones principales de una ficha Markdown
    llaves = (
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
    salida: dict[str, str] = {}
    if not cuerpo:
        return salida

    for llave in llaves:
        patron = (
            rf"(?im)^\s*[-*]*\s*\*\*{re.escape(llave)}:\*\*\s*(.+?)"
            r"(?=\n\s*[-*]*\s*\*\*[A-ZÁÉÍÓÚÑ][^:\n]*:\*\*|\n###|\Z)"
        )
        coincidencia = re.search(patron, cuerpo, flags=re.S | re.M)
        if coincidencia:
            salida[llave] = re.sub(r"\s+", " ", coincidencia.group(1)).strip()
    return salida


def build_chemicals_compact(
    id_enfermedad: str, crop: str | None = None, is_chile: bool = False
) -> str:
    rec = get_recommendation(id_enfermedad, crop=crop) or {}
    quimicos = rec.get("chemical_options") or []
    if not quimicos:
        return ""
    col_carencia = "IS" if is_chile else "TC"
    filas = [
        f"| Producto | Dosis / 100 L | {col_carencia} | Modo |",
        "| --- | --- | --- | --- |",
    ]
    for op in quimicos:
        dias = op.get("phi_days")
        valor = f"{dias} d" if dias is not None else "—"
        filas.append(
            f"| {op.get('product', '')} | {op.get('dose_per_100l', '')} | {valor} | {op.get('mode', '')} |"
        )
    return "\n".join(filas)


def already_showed_full_doc(
    historial: list[dict], intencion: str, nombre_es: str
) -> bool:
    for mensaje in historial or []:
        if mensaje.get("role") != "assistant":
            continue
        contenido = mensaje.get("content") or ""
        intencion_msg = (mensaje.get("intent") or "").strip()
        if intencion_msg == intencion and (
            "Localización" in contenido or "Síntomas y signos" in contenido
        ):
            return True
        if (
            intencion != "consulta_general"
            and nombre_es.lower() in contenido.lower()
            and len(contenido) > 500
        ):
            return True
    return False
