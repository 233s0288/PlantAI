from src.triage.rag import get_doc_by_id
from src.triage.recommendations import get_recommendation

DISEASE_LABELS = {
    "tizon_temprano": "tizón temprano",
    "mancha_gris": "mancha gris",
    "marchitez_por_fusarium": "marchitez por Fusarium",
    "polvillo_o_cenicilla": "polvillo o cenicilla",
    "consulta_general": "consulta general",
}

THANKS_MESSAGES = {
    "gracias",
    "muchas gracias",
    "ok",
    "okey",
    "okay",
    "va",
    "listo",
    "entendido",
}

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


def _resolve_disease_label(intent: str) -> str:
    rec = get_recommendation(intent) or {}
    if intent in DISEASE_LABELS:
        return DISEASE_LABELS[intent]
    if rec.get("disease"):
        return rec["disease"]
    return _humanize_intent_id(intent)


def _build_chemicals_compact(disease_id: str) -> str:
    rec = get_recommendation(disease_id) or {}
    chemicals = rec.get("chemical_options") or []
    if not chemicals:
        return ""
    rows = [
        "| Producto | Dosis / 100 L | TC | Modo |",
        "| --- | --- | --- | --- |",
    ]
    for opt in chemicals:
        phi = opt.get("phi_days")
        tc = f"{phi} d" if phi is not None else "—"
        rows.append(
            f"| {opt.get('product', '')} | {opt.get('dose_per_100l', '')} | {tc} | {opt.get('mode', '')} |"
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
        # Fallback solo para mensajes antiguos en SQLite sin intent persistido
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
) -> dict:
    facts = extract_facts(message, conv_state.get("collected_facts", {}))
    answered = _detect_answered_questions(
        history,
        message,
        conv_state.get("answered_triage", []),
    )

    prev_intent = conv_state.get("active_intent")
    predicted = nlp_result.get("intent", "consulta_general")
    confidence = float(nlp_result.get("confidence", 0.0) or 0.0)

    msg_clean = (message or "").strip().lower()
    is_thanks = msg_clean in THANKS_MESSAGES

    if is_thanks and prev_intent and prev_intent != "consulta_general":
        label_es = _resolve_disease_label(prev_intent)
        doc_prev = get_doc_by_id(prev_intent) or {}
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
    ):
        intent = prev_intent
        needs_triage = False
    else:
        intent = predicted
        needs_triage = bool(
            nlp_result.get("needs_triage", intent == "consulta_general")
        )

    is_chile_context = str(intent).startswith("chile_") or str(
        prev_intent or ""
    ).startswith("chile_")
    if (
        not is_chile_context
        and facts.get("posicion") == "hojas inferiores"
        and facts.get("patron") == "anillos concéntricos"
        and intent in ("consulta_general", "marchitez_por_fusarium")
    ):
        intent = "tizon_temprano"
        needs_triage = False

    doc = get_doc_by_id(intent) or {}
    body = (doc.get("body") or nlp_result.get("reply") or "").strip()
    citation = doc.get("source") or nlp_result.get("citation") or "Sin ficha registrada"
    raw_questions = (
        doc.get("triage_questions") or nlp_result.get("triage_questions") or []
    )

    label_es = _resolve_disease_label(intent)
    rec = get_recommendation(intent) or {}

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
            table_md = _build_chemicals_compact(intent)
            if table_md:
                sections.append(f"**Opciones referenciales (INTA):**\n{table_md}")
            else:
                sections.append(
                    "**Opciones referenciales (INTA):** sin control químico recomendado en el cuadro."
                )
            safety = rec.get("safety_note")
            if safety:
                sections.append(f"> {safety}")
        if is_worsen_q:
            sections.append(
                "**Si empeora:** avanza la defoliación desde la base, se comprometen tallos y frutos "
                "y cae el rendimiento; confirma con muestra o asesoría técnica antes de repetir aplicaciones."
            )
        reply = "\n\n".join(sections)

    elif already_showed_doc:
        reply = (
            f"Seguimos con **{label_es}**{facts_inline}. Si quieres ver dosis, tiempos de carencia "
            "o qué pasa si no se controla, indícalo y te lo detallo."
        )

    else:
        intro = (
            f"La hipótesis más compatible es **{label_es}**{facts_inline} "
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
