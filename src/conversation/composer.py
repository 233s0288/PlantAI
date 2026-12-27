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
        and (confidence < 0.60 or is_followup_q)
        and same_or_unset_crop
    ):
        intent = prev_intent
        needs_triage = False
    else:
        intent = predicted
        needs_triage = bool(
            nlp_result.get("needs_triage", intent == "consulta_general")
        )

    doc = get_doc_by_id(intent) or {}
    doc_crop = normalize_crop_name(doc.get("crop"))
    fact_crop = normalize_crop_name(facts.get("cultivo"))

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

    has_confirmed_crop = bool(fact_crop in ("chile", "tomate"))
    can_show_treatment_prep = is_treatment_q and (has_confirmed_crop or bool(history))

    if intent == "consulta_general":
        if resolved_crop == "chile":
            chile_reply, chile_q = chile_symptom_guidance(msg_clean)
            if chile_reply:
                return {
                    "intent": "consulta_general",
                    "crop": "chile",
                    "confidence": confidence,
                    "needs_triage": True,
                    "reply": chile_reply,
                    "citation": "knowledge_base/chile/",
                    "triage_questions": [chile_q] if chile_q else [],
                    "facts": facts,
                    "answered_triage": answered,
                }

            has_curl_or_yellow = bool(
                re.search(
                    r"\b(enrollad|crespa|achaparrad|amarill|virosis|virus)\b",
                    msg_low,
                )
                or facts.get("patron")
                in ("enrollamiento o deformación", "amarillamiento foliar")
            )

            if is_worsen_q:
                reply = (
                    f"Si no se atiende a tiempo en **chile**{facts_inline}, el daño suele avanzar "
                    "a brotes nuevos, flores y cuajado, debilitando la planta y reduciendo el rendimiento. "
                    "Si sospechas de virus o plagas chupadoras (mosca blanca, trips, pulgón), también puede "
                    "propagarse al resto del lote.\n\n"
                    "**Siguiente paso:** aísla las plantas más afectadas, revisa el envés y sube una foto en "
                    "`/diagnose` o consulta apoyo técnico local."
                )
            elif can_show_treatment_prep:
                prefix = ""
                if asks_differential:
                    prefix = (
                        "**Qué descartar primero:** daño por plaga chupadora (revisa envés/brotes), "
                        "pudrición de cuello/raíz por exceso de humedad o mancha foliar definida.\n\n"
                    )
                reply = (
                    f"{prefix}Antes de aplicar insumos en **chile**{facts_inline}, haz este control rápido:\n"
                    "- **Aisla el foco:** retira hojas o frutos muy dañados en bolsa cerrada sin sacudirlos sobre el lote.\n"
                    "- **Cuida el agua:** evita mojar el follaje y revisa si hay encharcamiento o exceso de humedad.\n"
                    "- **Confirma el agente:** revisa el envés con lupa o sube una foto en `/diagnose` para distinguir plaga de hongo."
                )
            elif asks_differential and has_curl_or_yellow:
                reply = (
                    f"**Qué descartar primero en chile**{facts_inline}:\n"
                    "- **Plagas chupadoras / vectores:** revisa el envés y brotes tiernos buscando mosca blanca, pulgones, trips o ácaros.\n"
                    "- **Virosis:** si el enrollamiento y amarillamiento se acompaña de mosaico, deformación marcada o achaparramiento.\n"
                    "- **Riego / estrés o nutrición:** si no hay insectos ni patrón viral claro, revisa exceso o falta de agua y raíces.\n\n"
                    "**Siguiente paso:** ¿ves insectos en el envés o mosaico en hojas jóvenes? También puedes subir una foto en `/diagnose`."
                )
            else:
                intro = (
                    f"Hola, revisemos tu planta de **chile** paso a paso{facts_inline}."
                    if not history
                    else f"Seguimos revisando tu planta de **chile**{facts_inline}."
                )
                summary = (
                    "Indícame si ves manchas, insectos, enrollamiento, daño en fruto o marchitez, "
                    "o sube una foto en `/diagnose`."
                )
                reply = f"{intro}\n\n{summary}"
                if remaining_questions:
                    reply += f"\n\n**Siguiente paso:** {remaining_questions[0]}"
        elif resolved_crop == "tomate":
            if can_show_treatment_prep:
                prefix = ""
                if asks_differential:
                    prefix = (
                        "**Qué descartar primero:** afectación vascular/tallo (corte longitudinal si hay marchitez), "
                        "mancha por humedad con anillos concéntricos y daño por insectos/ácaros.\n\n"
                    )
                reply = (
                    f"{prefix}Antes de aplicar insumos en **tomate**{facts_inline}, haz este control rápido:\n"
                    "- **Sanea:** retira hojas bajas o afectadas sin esparcir esporas al resto del surco.\n"
                    "- **Revisa el patrón:** fíjate si hay anillos concéntricos, bordes amarillos o tallo oscurecido.\n"
                    "- **Valida:** sube una foto en `/diagnose` para ubicar la ficha exacta."
                )
            else:
                intro = (
                    f"Hola, revisemos tu cultivo de **tomate** paso a paso{facts_inline}."
                    if not history
                    else f"Seguimos acotando el caso en **tomate**{facts_inline}."
                )
                summary = (
                    "Revisa si el daño está en hojas bajas o brotes, si hay anillos, bordes amarillos o tallo oscurecido, "
                    "y apóyalo con una foto en `/diagnose` antes de aplicar insumos."
                )
                reply = f"{intro}\n\n{summary}"
                if remaining_questions:
                    reply += f"\n\n**Siguiente paso:** {remaining_questions[0]}"
        else:
            intro = (
                f"Hola, revisemos tu cultivo paso a paso{facts_inline}."
                if not history
                else f"Seguimos acotando el caso{facts_inline}."
            )
            summary = (
                "Indícame si es **chile** o **tomate**, en qué parte notas el daño y si hay manchas, "
                "insectos o marchitez; también puedes subir una foto en `/diagnose`."
            )
            reply = f"{intro}\n\n{summary}"
            if remaining_questions:
                reply += f"\n\n**Siguiente paso:** {remaining_questions[0]}"

    elif is_treatment_q or is_worsen_q:
        sec = extract_structured_sections(body)
        sections = [f"### Guía de manejo — **{label_es}**{facts_inline}"]

        if is_treatment_q:
            context_lines = []
            if sec.get("Síntomas y signos"):
                context_lines.append(
                    f"- **Qué se observa:** {sec['Síntomas y signos']}"
                )
            if sec.get("Diagnóstico diferencial"):
                context_lines.append(
                    f"- **Cómo diferenciarlo:** {sec['Diagnóstico diferencial']}"
                )
            if sec.get("Condiciones predisponentes"):
                context_lines.append(
                    f"- **Favorecido por:** {sec['Condiciones predisponentes']}"
                )
            if context_lines:
                sections.append(
                    "**1. Contexto del problema**\n" + "\n".join(context_lines)
                )

            steps = []
            for label in (
                "Saneamiento inmediato",
                "Ambiente y cultivo",
                "Alternativas preventivas / biológicas",
                "Respaldo químico y rotación",
            ):
                if sec.get(label):
                    steps.append(f"- **{label}:** {sec[label]}")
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
                "avanza el daño a tejido sano, tallos o frutos y cae el rendimiento; "
                "confirma con muestra o asesoría técnica antes de repetir aplicaciones."
            )
            sections.append(f"**Si empeora:** {extra}")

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
        "crop": resolved_crop,
        "confidence": confidence,
        "needs_triage": needs_triage,
        "reply": reply,
        "citation": citation,
        "triage_questions": remaining_questions,
        "facts": facts,
        "answered_triage": answered,
    }
