import re

from src.conversation.constants import FACT_TOKENS
from src.conversation.formatters import (
    already_showed_full_doc,
    build_chemicals_compact,
    chile_symptom_guidance,
    extract_chile_management_sections,
    extract_structured_sections,
)
from src.conversation.kb_matcher import (
    clear_alias_cache,
    match_explicit_disease,
    resolve_disease_label,
)
from src.conversation.text_utils import (
    detect_crop_pivot,
    extract_facts,
    is_offtopic,
    is_thanks_message,
    normalize_crop_name,
    strip_accents,
)
from src.triage.rag import get_doc_by_id
from src.triage.recommendations import get_recommendation

__all__ = ["clear_alias_cache", "compose_turn", "extract_facts"]

PEST_OR_DAMAGE_RE = re.compile(
    r"\b(plaga|bicho|insecto|mosca|blanca|pulgon|trips|arana|larva|gusano|"
    r"mancha|lesion|pudricion|podredumbre|hongo|cenicilla|oidio|moho|marchitez|necrosis)\b"
)

QUESTION_LINE_RE = re.compile(
    r"\*\*(?:Pregunta clave|Pregunta para continuar|Siguiente paso):\*\*\s*(.+)",
    re.IGNORECASE,
)


def _normalize_question_key(q: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(q or "").strip())


def _is_advance_signal(msg_low: str) -> bool:
    clean = strip_accents(msg_low or "").strip()
    if not clean:
        return False
    if clean.startswith(("si", "no", "claro", "exacto", "ok", "dale")):
        return True
    return any(
        tok in clean
        for tok in (
            "no coincide",
            "siguiente pregunta",
            "otra pregunta",
            "continua",
            "avanza",
        )
    )


def _detect_answered_questions(
    history: list[dict],
    current_message: str,
    prev_answered: list[str],
    facts: dict | None = None,
) -> list[str]:
    answered = list(prev_answered or [])
    facts = facts or {}

    for fact_key in ("posicion", "patron", "humedad", "tallo"):
        if facts.get(fact_key) and fact_key not in answered:
            answered.append(fact_key)

    last_assistant = next(
        (
            m.get("content", "")
            for m in reversed(history)
            if m.get("role") == "assistant"
        ),
        "",
    )
    msg_low = (current_message or "").strip().lower()

    if not last_assistant or not msg_low:
        return answered

    last_low = last_assistant.lower()
    for category, tokens in FACT_TOKENS.items():
        if any(t in last_low for t in tokens) and (
            any(t in msg_low for t in tokens) or _is_advance_signal(msg_low)
        ):
            if category not in answered:
                answered.append(category)

    q_match = QUESTION_LINE_RE.search(last_assistant)
    if q_match and (len(msg_low) >= 2 or _is_advance_signal(msg_low)):
        q_key = f"q:{_normalize_question_key(q_match.group(1))[:90]}"
        if q_key not in answered:
            answered.append(q_key)

    return answered


def _ordered_pending_questions(
    raw_questions: list[str],
    answered: list[str],
    facts: dict,
    intent: str,
) -> list[str]:
    answered_set = set(answered or [])
    clean_qs = [str(q).strip() for q in (raw_questions or []) if str(q).strip()]
    if not clean_qs:
        return []

    idx_map = (
        facts.get("_triage_idx") if isinstance(facts.get("_triage_idx"), dict) else {}
    )
    start_idx = int(idx_map.get(intent, 0) or 0)
    rotated = (
        clean_qs[start_idx % len(clean_qs) :] + clean_qs[: start_idx % len(clean_qs)]
    )

    pending: list[str] = []
    for q_clean in rotated:
        q_key = f"q:{_normalize_question_key(q_clean)[:90]}"
        if q_key in answered_set:
            continue
        q_low = q_clean.lower()
        covered_by_fact = any(
            cat in answered_set
            and facts.get(cat)
            and any(tok in q_low for tok in tokens)
            for cat, tokens in FACT_TOKENS.items()
        )
        if not covered_by_fact:
            pending.append(q_clean)
    return pending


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
    prev_state_facts = dict(conv_state.get("collected_facts") or {})
    prev_cultivo = normalize_crop_name(prev_state_facts.get("cultivo"))
    if prev_cultivo in ("chile", "tomate"):
        prev_state_facts["cultivo"] = prev_cultivo
    facts = extract_facts(message, prev_state_facts)

    msg_norm = strip_accents(message or "")
    user_mentioned_crop = bool(re.search(r"\b(chile|aji|jitomate|tomate)\b", msg_norm))

    crop_norm = normalize_crop_name(crop)
    if (
        not user_mentioned_crop
        and not prev_cultivo
        and crop_norm in ("tomate", "chile")
    ):
        facts["cultivo"] = crop_norm

    answered = _detect_answered_questions(
        history,
        message,
        conv_state.get("answered_triage", []),
        facts=facts,
    )

    prev_intent = conv_state.get("active_intent")
    predicted = nlp_result.get("intent", "consulta_general")
    confidence = float(nlp_result.get("confidence", 0.0) or 0.0)
    msg_clean = (message or "").strip().lower()

    # 1. Cambio de cultivo o reinicio explícito
    pivot = detect_crop_pivot(msg_clean)
    if pivot is not None:
        if pivot in ("chile", "tomate"):
            new_facts = extract_facts(message, {"cultivo": pivot})
            crop_msg = (
                f"Entendido, cambiamos a **{pivot}**. "
                "¿Qué síntomas notas (hojas, brotes, tallo o frutos) o quieres subir una foto en `/diagnose`?"
            )
            if len(new_facts) > 1:
                resumen = ", ".join(
                    f"{k}: {v}" for k, v in new_facts.items() if k != "cultivo"
                )
                crop_msg = (
                    f"Entendido, cambiamos a **{pivot}** *(anoté {resumen})*. "
                    "¿Qué más notas en el lote o quieres subir una foto en `/diagnose`?"
                )
        else:
            new_facts = {}
            crop_msg = "Listo, reiniciamos el caso. ¿Qué cultivo estás revisando y qué síntomas presenta?"

        return {
            "intent": "consulta_general",
            "crop": pivot if pivot in ("chile", "tomate") else (crop_norm or "auto"),
            "confidence": 1.0,
            "needs_triage": True,
            "reply": crop_msg,
            "citation": "Sin ficha registrada",
            "triage_questions": ["¿En qué parte de la planta notas el problema?"],
            "facts": new_facts,
            "answered_triage": [],
        }

    # 2. Mensaje fuera de alcance agrícola
    if is_offtopic(msg_clean):
        fallback_crop = facts.get("cultivo") or crop_norm or "auto"
        return {
            "intent": prev_intent or "consulta_general",
            "crop": fallback_crop,
            "confidence": confidence,
            "needs_triage": False,
            "reply": "Solo puedo ayudarte con consultas, triaje y manejo de **tomate** y **chile** (síntomas, fotos en `/diagnose` o referencias de manejo).",
            "citation": "Sin ficha registrada",
            "triage_questions": [],
            "facts": facts,
            "answered_triage": answered,
        }

    # 3. Cierre / agradecimiento
    if is_thanks_message(msg_clean) and (prev_intent or facts.get("cultivo")):
        if prev_intent and prev_intent != "consulta_general":
            doc_prev = get_doc_by_id(prev_intent) or {}
            label_es = resolve_disease_label(prev_intent, doc_prev)
            citation_prev = (
                doc_prev.get("source")
                or nlp_result.get("citation")
                or "Sin ficha registrada"
            )
            prev_crop_val = (
                normalize_crop_name(doc_prev.get("crop"))
                or facts.get("cultivo")
                or crop_norm
                or "auto"
            )
            reply_thanks = (
                f"De nada. Seguimos con la referencia de **{label_es}**; si notas "
                "cambios en tallos o frutos o quieres revisar otro lote, dime y lo vemos."
            )
        else:
            prev_crop_val = facts.get("cultivo") or crop_norm or "auto"
            crop_txt = (
                f" de **{prev_crop_val}**"
                if prev_crop_val in ("chile", "tomate")
                else ""
            )
            citation_prev = "Sin ficha registrada"
            reply_thanks = (
                f"De nada. Cuando quieras retomar el caso{crop_txt} o subir una foto en "
                "`/diagnose`, dime y continuamos."
            )

        return {
            "intent": prev_intent or "consulta_general",
            "crop": prev_crop_val,
            "confidence": confidence,
            "needs_triage": False,
            "reply": reply_thanks,
            "citation": citation_prev,
            "triage_questions": [],
            "facts": facts,
            "answered_triage": answered,
        }

    msg_low = strip_accents(message or "")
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
            "que uso",
            "que hago",
            "como lo",
            "que sigue",
        )
    )
    asks_differential = any(
        k in msg_low for k in ("descart", "diferenc", "disting", "que es", "cual es")
    )
    is_worsen_q = any(
        k in msg_low for k in ("empeora", "pasa si", "consecuencia", "grave", "pierdo")
    )
    is_followup_q = is_treatment_q or asks_differential or is_worsen_q
    reports_pest_or_damage = bool(PEST_OR_DAMAGE_RE.search(msg_low))

    prev_crop = (
        normalize_crop_name((get_doc_by_id(prev_intent) or {}).get("crop"))
        if prev_intent and prev_intent != "consulta_general"
        else ""
    )
    active_crop = facts.get("cultivo") or prev_crop or None
    same_or_unset_crop = (not facts.get("cultivo")) or (
        facts.get("cultivo") == prev_crop
    )
    explicit_doc_id = match_explicit_disease(msg_clean, active_crop=active_crop)

    vision_conf = float(vision_confidence or 0.0)
    hypothesis_threshold = min(confidence_threshold, 0.40)
    vision_is_low_conf = bool(vision_label) and vision_conf < confidence_threshold

    if vision_label and vision_conf >= confidence_threshold:
        intent = vision_label
        needs_triage = False
    elif (
        vision_label
        and vision_conf >= hypothesis_threshold
        and predicted == "consulta_general"
    ):
        intent = vision_label
        needs_triage = True
    elif explicit_doc_id and (
        predicted == "consulta_general"
        or confidence < 0.75
        or explicit_doc_id != predicted
    ):
        intent = explicit_doc_id
        needs_triage = False
    elif (
        prev_intent
        and prev_intent != "consulta_general"
        and predicted == "consulta_general"
        and (confidence < 0.60 or is_followup_q or _is_advance_signal(msg_clean))
        and same_or_unset_crop
    ):
        intent = prev_intent
        needs_triage = bool(conv_state.get("needs_triage")) and not is_treatment_q
    else:
        intent = predicted
        needs_triage = bool(
            nlp_result.get("needs_triage", intent == "consulta_general")
        )

    doc = get_doc_by_id(intent) or {}
    doc_crop = normalize_crop_name(doc.get("crop"))
    fact_crop = normalize_crop_name(facts.get("cultivo"))

    # Freno anti-falso-sano: si el usuario describe plagas/daño o pide dosis sobre *_sano, abrir triaje
    if str(intent).endswith("_sano") and (reports_pest_or_damage or is_treatment_q):
        needs_triage = True
        if reports_pest_or_damage and not explicit_doc_id:
            intent = "consulta_general"
            doc = {}
            doc_crop = ""

    is_chile_context = fact_crop == "chile" or (
        not fact_crop and (doc_crop == "chile" or str(intent).startswith("chile_"))
    )

    if (
        not is_chile_context
        and facts.get("posicion") == "hojas inferiores"
        and facts.get("patron") == "anillos concéntricos"
        and intent in ("consulta_general", "marchitez_por_fusarium")
    ):
        intent = "tizon_temprano"
        doc = get_doc_by_id(intent) or {}
        doc_crop = normalize_crop_name(doc.get("crop"))
        is_chile_context = False
        needs_triage = False

    if intent == "consulta_general" and fact_crop in ("chile", "tomate"):
        resolved_crop = fact_crop
    else:
        resolved_crop = (
            fact_crop
            or doc_crop
            or ("chile" if is_chile_context else (crop_norm or "auto"))
        )

    body = (doc.get("body") or nlp_result.get("reply") or "").strip()
    citation = doc.get("source") or nlp_result.get("citation") or "Sin ficha registrada"
    raw_questions = (
        doc.get("triage_questions") or nlp_result.get("triage_questions") or []
    )

    label_es = resolve_disease_label(intent, doc, crop=resolved_crop)
    rec = get_recommendation(intent, crop=resolved_crop) or {}

    already_showed_doc = already_showed_full_doc(history, intent, label_es)

    # Si el usuario respondió en un turno de triaje previo, avanzar el índice de esa ficha
    idx_map = (
        dict(facts.get("_triage_idx") or {})
        if isinstance(facts.get("_triage_idx"), dict)
        else {}
    )
    if raw_questions and (
        _is_advance_signal(msg_clean)
        or (prev_intent == intent and bool(conv_state.get("needs_triage")))
    ):
        cur_idx = int(idx_map.get(intent, 0) or 0)
        idx_map[intent] = (cur_idx + 1) % len(raw_questions)
        facts["_triage_idx"] = idx_map

    remaining_questions = _ordered_pending_questions(
        raw_questions, answered, facts, intent
    )

    if vision_is_low_conf and remaining_questions and not is_treatment_q:
        needs_triage = True

    facts_visible = {k: v for k, v in facts.items() if not str(k).startswith("_")}
    facts_inline = ""
    if facts_visible:
        parts = [f"{k}: {v}" for k, v in facts_visible.items()]
        facts_inline = f" *(Datos anotados: {', '.join(parts)})*"

    has_confirmed_crop = bool(fact_crop in ("chile", "tomate"))
    can_show_treatment_prep = is_treatment_q and (has_confirmed_crop or bool(history))

    if intent == "consulta_general":
        if resolved_crop == "chile":
            chile_reply, chile_q = chile_symptom_guidance(msg_clean)
            if chile_reply:
                q_list = [chile_q] if chile_q else remaining_questions[:1]
                return {
                    "intent": "consulta_general",
                    "crop": "chile",
                    "confidence": confidence,
                    "needs_triage": True,
                    "reply": chile_reply,
                    "citation": "knowledge_base/chile/",
                    "triage_questions": q_list,
                    "facts": facts,
                    "answered_triage": answered,
                }

            reply = (
                f"Seguimos revisando tu planta de **chile**{facts_inline}. "
                "Indícame si ves manchas, insectos en el envés, enrollamiento o daño en fruto, "
                "o sube una foto en `/diagnose`."
            )
            if remaining_questions:
                reply += f"\n\n**Pregunta para continuar:** {remaining_questions[0]}"
        elif resolved_crop == "tomate":
            reply = (
                f"Seguimos acotando el caso en **tomate**{facts_inline}. "
                "Revisa si el daño está en hojas bajas o brotes, si hay anillos, bordes amarillos o tallo oscurecido."
            )
            if remaining_questions:
                reply += f"\n\n**Pregunta para continuar:** {remaining_questions[0]}"
        else:
            reply = (
                f"Seguimos acotando el caso{facts_inline}. "
                "Indícame si es **chile** o **tomate**, en qué parte notas el daño y si hay manchas o insectos."
            )
            if remaining_questions:
                reply += f"\n\n**Pregunta para continuar:** {remaining_questions[0]}"

    elif is_treatment_q or is_worsen_q:
        sec = extract_structured_sections(body)
        sections = [f"### Guía de manejo — **{label_es}**{facts_inline}"]

        if str(intent).endswith("_sano") and reports_pest_or_damage:
            sections.append(
                "> Nota: la muestra se clasificó como sana, pero reportas daño/plagas; "
                "confirma primero el agente antes de aplicar insumos."
            )

        if is_treatment_q:
            context_lines = []
            for k in (
                "Síntomas y signos",
                "Diagnóstico diferencial",
                "Condiciones predisponentes",
            ):
                if sec.get(k):
                    context_lines.append(f"- **{k}:** {sec[k]}")
            if context_lines:
                sections.append(
                    "**1. Contexto del problema**\n" + "\n".join(context_lines)
                )

            steps = [
                f"- **{lbl}:** {sec[lbl]}"
                for lbl in (
                    "Saneamiento inmediato",
                    "Ambiente y cultivo",
                    "Alternativas preventivas / biológicas",
                    "Respaldo químico y rotación",
                )
                if sec.get(lbl)
            ]
            if steps:
                sections.append("**2. Plan de acción escalonado**\n" + "\n".join(steps))
            else:
                cultural = " ".join(rec.get("cultural_actions") or [])
                if cultural:
                    sections.append(f"**2. Medidas culturales:** {cultural}")

            table_md = build_chemicals_compact(
                intent, crop=resolved_crop, is_chile=is_chile_context
            )
            if table_md:
                titulo_tabla = (
                    "Referencia química (COFEPRIS / INIFAP)"
                    if is_chile_context
                    else "Referencia histórica (INTA)"
                )
                sections.append(f"**3. {titulo_tabla}:**\n{table_md}")
            else:
                chile_sections = extract_chile_management_sections(body)
                if chile_sections:
                    sections.extend(chile_sections)

            if sec.get("Cuándo escalar"):
                sections.append(f"**4. Cuándo escalar:** {sec['Cuándo escalar']}")

            safety = rec.get("safety_note")
            if safety:
                sections.append(f"> {safety}")
            elif resolved_crop == "chile" and citation != "Sin ficha registrada":
                sections.append(
                    f"> Verificar registro fitosanitario, etiqueta/marbete local, EPP y carencia ({citation})."
                )

        if is_worsen_q:
            extra = sec.get("Cuándo escalar") or (
                "avanza el daño a tejido sano, tallos o frutos y cae el rendimiento."
            )
            sections.append(f"**Si empeora:** {extra}")

        reply = "\n\n".join(sections)

    elif needs_triage and remaining_questions:
        conf_note = (
            f" ({round(vision_conf * 100)}% · hipótesis)" if vision_is_low_conf else ""
        )
        reply = (
            f"Hipótesis en revisión: **{label_es}**{conf_note}{facts_inline}.\n\n"
            f"**Pregunta para continuar:** {remaining_questions[0]}"
        )

    elif already_showed_doc and not remaining_questions:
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
        reply = f"{intro}\n\n{body}".strip() if not already_showed_doc else intro
        if remaining_questions:
            reply += f"\n\n**Pregunta para continuar:** {remaining_questions[0]}"

    return {
        "intent": intent,
        "crop": resolved_crop,
        "confidence": confidence,
        "needs_triage": needs_triage
        or bool(remaining_questions and vision_is_low_conf),
        "reply": reply,
        "citation": citation,
        "triage_questions": remaining_questions,
        "facts": facts,
        "answered_triage": answered,
    }
