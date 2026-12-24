import re

from src.triage.rag import get_doc_by_id
from src.triage.recommendations import get_recommendation

THANKS_MESSAGES = {
    "gracias",
    "muchas gracias",
    "mil gracias",
    "ok",
    "okey",
    "okay",
    "va",
    "listo",
    "entendido",
    "perfecto",
    "sale",
    "ya quedó",
    "ya quedo",
}

CROP_PIVOT_PATTERNS = (
    r"\bhablemos del?\s+(chile|ají|aji|tomate|jitomate)\b",
    r"\bcamb(?:ia|iemos|io)\s+(?:a|de)?\s*(?:cultivo|tema|planta)?\b",
    r"\bahora\s+(?:es|con|en)\s+(chile|tomate|jitomate)\b",
    r"\botro\s+(?:cultivo|lote|caso)\b",
)

RESET_PATTERNS = (
    "empezar de cero",
    "empezamos de cero",
    "reiniciar",
    "reset",
    "nueva consulta",
    "olvida lo anterior",
)

OFFTOPIC_PATTERNS = (
    "chiste",
    "futbol",
    "fútbol",
    "película",
    "pelicula",
    "bitcoin",
    "cripto",
    "horóscopo",
    "horoscopo",
    "receta de pastel",
)

FACT_TOKENS = {
    "posicion": (
        "hoja",
        "abajo",
        "inferior",
        "superior",
        "brote",
        "tallo",
        "raíz",
        "raiz",
        "fruto",
    ),
    "patron": (
        "anillo",
        "círculo",
        "circulo",
        "mancha",
        "perfor",
        "amarill",
        "marchit",
    ),
    "humedad": ("humedad", "riego", "lluvia", "rocío", "rocio", "mojad"),
}


def extract_facts(message: str, current_facts: dict | None = None) -> dict:
    facts = dict(current_facts or {})
    low = (message or "").lower()

    if "jitomate" in low or "tomate" in low:
        facts["cultivo"] = "tomate"
    elif re.search(r"\b(chile|ají|aji)\b", low):
        facts["cultivo"] = "chile"

    if any(k in low for k in ("hojas bajas", "hojas inferiores", "de abajo", "abajo")):
        facts["posicion"] = "hojas inferiores"
    elif any(k in low for k in ("brotes nuevos", "arriba", "superiores")):
        facts["posicion"] = "brotes superiores"

    if any(k in low for k in ("anillos", "círculos", "circulos", "diana")):
        facts["patron"] = "anillos concéntricos"
    elif any(k in low for k in ("polvo blanco", "cenicilla")):
        facts["patron"] = "polvo blanquecino"

    if any(k in low for k in ("tallo", "vascular", "oscuro al cortar", "oscurecido")):
        facts["tallo"] = "posible afectación vascular"

    if any(
        k in low
        for k in ("lluvia", "riego excesivo", "mucha humedad", "rocío", "rocio")
    ):
        facts["humedad"] = "alta o frecuente"

    return facts


def _normalize_thanks(msg_clean: str) -> bool:
    if msg_clean in THANKS_MESSAGES:
        return True
    tokens = set(re.findall(r"[a-záéíóúñ]+", msg_clean))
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
                "quedó",
                "listo",
                "va",
                "bien",
                "jaja",
                "jajaja",
            }
        )
        and len(tokens) <= 5
    )


def _detect_crop_pivot(msg_low: str) -> str | None:
    if any(p in msg_low for p in RESET_PATTERNS):
        return "__reset__"
    for pat in CROP_PIVOT_PATTERNS:
        m = re.search(pat, msg_low)
        if m:
            crop = m.group(1) if m.lastindex else ""
            if crop in ("chile", "ají", "aji"):
                return "chile"
            if crop in ("tomate", "jitomate"):
                return "tomate"
            return "__reset__"
    if re.search(r"\b(chile|ají|aji)\b", msg_low) and any(
        w in msg_low
        for w in ("hablar", "ver", "revisar", "consultar", "diagnóstico", "diagnostico")
    ):
        return "chile"
    return None


def _is_offtopic(msg_low: str) -> bool:
    agri_hints = (
        "hoja",
        "tallo",
        "fruto",
        "raíz",
        "raiz",
        "riego",
        "plaga",
        "hongo",
        "virus",
        "dosis",
        "tizón",
        "tizon",
        "chile",
        "tomate",
    )
    return any(p in msg_low for p in OFFTOPIC_PATTERNS) and not any(
        h in msg_low for h in agri_hints
    )


def _chile_symptom_guidance(msg_low: str) -> tuple[str | None, str | None]:
    if any(
        k in msg_low
        for k in (
            "insecto",
            "insectos",
            "bicho",
            "bichos",
            "plaga",
            "mosquita",
            "mosca",
            "pulgón",
            "pulgon",
            "trips",
            "araña",
            "arana",
            "gusano",
            "picudo",
        )
    ):
        return (
            "En **chile**, cuando hay muchos insectos conviene ubicar el grupo antes de aplicar:\n"
            "- **Mosca blanca** (`chile_mosca_blanca`): insectos blancos pequeños en el envés que vuelan al mover la planta.\n"
            "- **Pulgones** (`chile_pulgones`): colonias en brotes tiernos, a veces con melaza pegajosa.\n"
            "- **Trips** (`chile_trips`): insectos muy delgados y rápidos; raspan hojas o deforman brotes.\n"
            "- **Araña roja** (`chile_arana_roja`): ácaros diminutos con punteado claro o telaraña fina.\n\n"
            "**Siguiente paso:** indícame color, ubicación o si hay daño en fruto, o sube una foto en `/diagnose`.",
            "¿De qué color o tamaño son los insectos y en qué parte del chile se concentran?",
        )
    if any(
        k in msg_low
        for k in ("secó", "seco", "seca", "marchit", "triste", "caída", "caida")
    ):
        return (
            "En **chile**, si la planta se seca o marchita conviene descartar raíz, cuello y patógenos vasculares:\n"
            "- **Verticillium** (`chile_verticillium`): marchitez progresiva o en un lado del tallo.\n"
            "- **Nemátodos** (`chile_nematodos_meloidogyne`): plantas débiles con agallas o nódulos en raíz.\n"
            "- **Humedad / cuello**: revisar si hay pudrición en la base o sustrato encharcado/seco.\n\n"
            "**Siguiente paso:** revisa si el tallo está oscurecido por dentro o si la raíz tiene nódulos.",
            "¿La marchitez es en toda la planta o por ramas, y cómo se ve la base del tallo o la raíz?",
        )
    return None, None


def _extract_chile_management_sections(body: str) -> list[str]:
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


def _detect_answered_questions(
    history: list[dict],
    current_message: str,
    prev_answered: list[str],
) -> list[str]:
    answered = list(prev_answered or [])
    last_assistant = next(
        (
            m.get("content", "")
            for m in reversed(history)
            if m.get("role") == "assistant"
        ),
        "",
    ).lower()
    msg_low = (current_message or "").lower()

    if not last_assistant or not msg_low.strip():
        return answered

    for category, tokens in FACT_TOKENS.items():
        if any(t in last_assistant for t in tokens) and (
            any(t in msg_low for t in tokens)
            or msg_low.strip().startswith(("sí", "si", "no", "claro", "exacto"))
        ):
            if category not in answered:
                answered.append(category)
    return answered


def _humanize_intent_id(intent: str) -> str:
    clean = (intent or "").strip()
    if clean.startswith("chile_"):
        clean = clean[len("chile_") :]
    return clean.replace("_", " ")


def _resolve_disease_label(intent: str, doc: dict | None = None, crop: str | None = None) -> str:
    doc = doc if doc is not None else (get_doc_by_id(intent) or {})
    if doc.get("disease"):
        return str(doc["disease"]).strip()
    rec = get_recommendation(intent, crop=crop) or {}
    if rec.get("disease"):
        return str(rec["disease"]).strip()
    return _humanize_intent_id(intent)

def _build_chemicals_compact(disease_id: str, crop: str | None = None, is_chile: bool = False) -> str:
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

def _already_showed_doc(history: list[dict], intent: str, label_es: str) -> bool:
    for m in history or []:
        if m.get("role") != "assistant":
            continue
        msg_intent = (m.get("intent") or "").strip()
        if msg_intent:
            if msg_intent == intent:
                return True
            continue
        if (
            intent != "consulta_general"
            and label_es.lower() in (m.get("content") or "").lower()
        ):
            return True
    return False


def compose_turn(
    *,
    message: str,
    nlp_result: dict,
    conv_state: dict,
    history: list[dict],
    vision_label: str | None = None,
    vision_confidence: float | None = None,
    confidence_threshold: float = 0.70,
    crop: str | None = None,
) -> dict:
    facts = extract_facts(message, conv_state.get("collected_facts", {}))

    crop_norm = (crop or "").strip().lower()
    if crop_norm in ("tomate", "chile"):
        facts["cultivo"] = crop_norm

    answered = _detect_answered_questions(
        history,
        message,
        conv_state.get("answered_triage", []),
    )

    prev_intent = conv_state.get("active_intent")
    predicted = nlp_result.get("intent", "consulta_general")
    confidence = float(nlp_result.get("confidence", 0.0) or 0.0)

    msg_clean = (message or "").strip().lower()

    # 1. Cambio de cultivo o reinicio explícito
    pivot = _detect_crop_pivot(msg_clean)
    if pivot is not None:
        new_facts = {"cultivo": pivot} if pivot in ("chile", "tomate") else {}
        crop_msg = (
            "Entendido, cambiamos a **chile**. ¿Qué síntomas notas (hojas, brotes, tallo o frutos) o quieres subir una foto en `/diagnose`?"
            if pivot == "chile"
            else (
                "Entendido, cambiamos a **tomate**. ¿Qué síntomas notas o quieres subir una foto en `/diagnose`?"
                if pivot == "tomate"
                else "Listo, reiniciamos el caso. ¿Qué cultivo estás revisando y qué síntomas presenta?"
            )
        )
        return {
            "intent": "consulta_general",
            "confidence": 1.0,
            "needs_triage": True,
            "reply": crop_msg,
            "citation": "Sin ficha registrada",
            "triage_questions": ["¿En qué parte de la planta notas el problema?"],
            "facts": new_facts,
            "answered_triage": [],
        }

    # 2. Mensaje fuera de alcance agrícola
    if _is_offtopic(msg_clean):
        return {
            "intent": prev_intent or "consulta_general",
            "confidence": confidence,
            "needs_triage": False,
            "reply": "Solo puedo ayudarte con consultas, triaje y manejo de **tomate** y **chile** (síntomas, fotos en `/diagnose` o referencias de manejo).",
            "citation": "Sin ficha registrada",
            "triage_questions": [],
            "facts": facts,
            "answered_triage": answered,
        }

    # 3. Cierre / agradecimiento
    is_thanks = _normalize_thanks(msg_clean)
    if is_thanks and prev_intent and prev_intent != "consulta_general":
        doc_prev = get_doc_by_id(prev_intent) or {}
        label_es = _resolve_disease_label(prev_intent, doc_prev)
        citation_prev = (
            doc_prev.get("source")
            or nlp_result.get("citation")
            or "Sin ficha registrada"
        )
        return {
            "intent": prev_intent,
            "confidence": confidence,
            "needs_triage": False,
            "reply": (
                f"De nada. Seguimos con la referencia de **{label_es}**; si notas "
                "cambios en tallos o frutos o quieres revisar otro lote, dime y lo vemos."
            ),
            "citation": citation_prev,
            "triage_questions": [],
            "facts": facts,
            "answered_triage": answered,
        }

    if vision_label and (vision_confidence or 0.0) >= confidence_threshold:
        intent = vision_label
        needs_triage = False
    elif (
        prev_intent
        and prev_intent != "consulta_general"
        and predicted == "consulta_general"
        and confidence < 0.60
        and facts.get("cultivo") == (get_doc_by_id(prev_intent) or {}).get("crop")
    ):
        intent = prev_intent
        needs_triage = False
    else:
        intent = predicted
        needs_triage = bool(
            nlp_result.get("needs_triage", intent == "consulta_general")
        )

    doc = get_doc_by_id(intent) or {}
    doc_crop = str(doc.get("crop") or "").lower()

    if (
        facts.get("cultivo") in ("chile", "tomate")
        and doc_crop in ("chile", "tomate")
        and doc_crop != facts["cultivo"]
    ):
        intent = "consulta_general"
        doc = {}
        doc_crop = ""
        needs_triage = True
        
    is_chile_context = (
        doc_crop == "chile"
        or facts.get("cultivo") == "chile"
        or str(intent).startswith("chile_")
    )

    if (
        not is_chile_context
        and facts.get("posicion") == "hojas inferiores"
        and facts.get("patron") == "anillos concéntricos"
        and intent in ("consulta_general", "marchitez_por_fusarium")
    ):
        intent = "tizon_temprano"
        doc = get_doc_by_id(intent) or {}
        needs_triage = False

    body = (doc.get("body") or nlp_result.get("reply") or "").strip()
    citation = doc.get("source") or nlp_result.get("citation") or "Sin ficha registrada"
    raw_questions = (
        doc.get("triage_questions") or nlp_result.get("triage_questions") or []
    )

    label_es = _resolve_disease_label(intent, doc, crop=facts.get("cultivo"))
    rec = get_recommendation(intent, crop=facts.get("cultivo")) or {}

    msg_low = (message or "").lower()
    is_treatment_q = any(
        k in msg_low
        for k in (
            "trat",
            "cura",
            "fungicida",
            "aplicar",
            "aplico",
            "dosis",
            "carencia",
            "manejo",
            "control",
            "recomienda",
            "producto",
            "pongo",
            "echo",
            "qué uso",
            "que uso",
        )
    )
    is_worsen_q = any(
        k in msg_low for k in ("empeora", "pasa si", "consecuencia", "grave", "pierdo")
    )

    already_showed_doc = _already_showed_doc(history, intent, label_es)

    remaining_questions = []
    if needs_triage:
        for q in raw_questions:
            q_low = q.lower()
            already_covered = any(
                cat in answered and any(tok in q_low for tok in tokens)
                for cat, tokens in FACT_TOKENS.items()
            )
            if not already_covered:
                remaining_questions.append(q)

    facts_inline = ""
    if facts:
        parts = [f"{k}: {v}" for k, v in facts.items()]
        facts_inline = f" *(Datos anotados: {', '.join(parts)})*"

    if intent == "consulta_general":
        if facts.get("cultivo") == "chile":
            chile_reply, chile_q = _chile_symptom_guidance(msg_clean)
            if chile_reply:
                return {
                    "intent": "consulta_general",
                    "confidence": confidence,
                    "needs_triage": True,
                    "reply": chile_reply,
                    "citation": "knowledge_base/chile/",
                    "triage_questions": [chile_q] if chile_q else [],
                    "facts": facts,
                    "answered_triage": answered,
                }
            intro = f"Seguimos revisando tu planta de **chile**{facts_inline}."
            summary = (
                "Indícame si ves manchas, insectos, enrollamiento, daño en fruto o marchitez, "
                "o sube una foto en `/diagnose`."
            )
        else:
            intro = (
                "Hola, revisemos tu cultivo paso a paso."
                if not history
                else f"Seguimos acotando el caso{facts_inline}."
            )
            summary = (
                "Revisa si el daño está en hojas bajas o brotes, si hay bordes definidos o exudados, "
                "y apóyalo con una foto en `/diagnose` antes de aplicar insumos."
            )
        reply = f"{intro}\n\n{summary}"
        if remaining_questions:
            reply += f"\n\n**Siguiente paso:** {remaining_questions[0]}"

    elif is_treatment_q or is_worsen_q:
        sections = [f"### Manejo y seguimiento — **{label_es}**{facts_inline}"]
        if is_treatment_q:
            cultural = " ".join(rec.get("cultural_actions") or [])
            if cultural:
                sections.append(f"**Medidas culturales:** {cultural}")
            table_md = _build_chemicals_compact(
                intent, crop=facts.get("cultivo"), is_chile=is_chile_context
            )
            if table_md:
                titulo_tabla = (
                    "Opciones referenciales (COFEPRIS / INIFAP)"
                    if is_chile_context
                    else "Opciones referenciales (INTA)"
                )
                sections.append(f"**{titulo_tabla}:**\n{table_md}")
            else:
                chile_sections = _extract_chile_management_sections(body)
                if chile_sections:
                    sections.extend(chile_sections)
                else:
                    sections.append(
                        "**Manejo referencial:** sin tabla química registrada; revisar ficha y etiqueta local."
                    )
            safety = rec.get("safety_note")
            if safety:
                sections.append(f"> {safety}")
            elif doc_crop == "chile" and citation != "Sin ficha registrada":
                sections.append(
                    f"> Verificar registro fitosanitario, etiqueta/marbete local, EPP y carencia ({citation})."
                )
        if is_worsen_q:
            sections.append(
                "**Si empeora:** avanza el daño a tejido sano, tallos o frutos y cae el rendimiento; "
                "confirma con muestra o asesoría técnica antes de repetir aplicaciones."
            )
        reply = "\n\n".join(sections)

    elif already_showed_doc:
        reply = (
            f"Seguimos con **{label_es}**{facts_inline}. Si quieres ver dosis, tiempos de carencia "
            "o qué pasa si no se controla, indícalo y te lo detallo."
        )

    else:
        agent_note = f" (*{doc['agent']}*)" if doc.get("agent") else ""
        intro = (
            f"La hipótesis más compatible es **{label_es}**{agent_note}{facts_inline} "
            "(orientación local; no sustituye diagnóstico de laboratorio)."
        )
        reply = f"{intro}\n\n{body}".strip()
        if remaining_questions:
            reply += f"\n\n**Pregunta clave:** {remaining_questions[0]}"

    return {
        "intent": intent,
        "confidence": confidence,
        "needs_triage": needs_triage,
        "reply": reply,
        "citation": citation,
        "triage_questions": remaining_questions,
        "facts": facts,
        "answered_triage": answered,
    }
