import re

from src.conversacion.constants import FACT_TOKENS
from src.conversacion.formatters import (
    already_showed_full_doc,
    build_chemicals_compact,
    chile_symptom_guidance,
    extract_chile_management_sections,
    extract_structured_sections,
)
from src.conversacion.kb_matcher import (
    clear_alias_cache,
    match_explicit_disease,
    resolve_disease_label,
)
from src.conversacion.text_utils import (
    detect_crop_pivot,
    extract_facts,
    is_offtopic,
    is_thanks_message,
    normalize_crop_name,
    strip_accents,
)
from src.triaje.rag import get_doc_by_id
from src.triaje.recommendations import get_recommendation

__all__ = ["clear_alias_cache", "compose_turn", "extract_facts"]

REGEX_PLAGA_O_DANO = re.compile(
    r"\b(plaga|bicho|insecto|mosca|blanca|pulgon|trips|arana|larva|gusano|"
    r"mancha|lesion|pudricion|podredumbre|hongo|cenicilla|oidio|moho|marchitez|necrosis)\b"
)

REGEX_PREGUNTA = re.compile(
    r"\*\*(?:Pregunta clave|Pregunta para continuar|Siguiente paso):\*\*\s*(.+)",
    re.IGNORECASE,
)


def _clave_pregunta(pregunta: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(pregunta or "").strip())


def _es_respuesta_avance(texto_minusculas: str) -> bool:
    limpio = strip_accents(texto_minusculas or "").strip()
    if not limpio:
        return False
    if limpio.startswith(("si", "no", "claro", "exacto", "ok", "dale")):
        return True
    return any(
        frase in limpio
        for frase in (
            "no coincide",
            "siguiente pregunta",
            "otra pregunta",
            "continua",
            "avanza",
        )
    )


def _detectar_preguntas_respondidas(
    historial: list[dict],
    mensaje_actual: str,
    previas: list[str],
    datos: dict | None = None,
) -> list[str]:
    respondidas = list(previas or [])
    datos = datos or {}

    for llave in ("posicion", "patron", "humedad", "tallo"):
        if datos.get(llave) and llave not in respondidas:
            respondidas.append(llave)

    ultimo_asistente = next(
        (
            m.get("content", "")
            for m in reversed(historial)
            if m.get("role") == "assistant"
        ),
        "",
    )
    msg_min = (mensaje_actual or "").strip().lower()

    if not ultimo_asistente or not msg_min:
        return respondidas

    ultimo_min = ultimo_asistente.lower()
    for categoria, palabras in FACT_TOKENS.items():
        if any(p in ultimo_min for p in palabras) and (
            any(p in msg_min for p in palabras) or _es_respuesta_avance(msg_min)
        ):
            if categoria not in respondidas:
                respondidas.append(categoria)

    coincidencia = REGEX_PREGUNTA.search(ultimo_asistente)
    if coincidencia and (len(msg_min) >= 2 or _es_respuesta_avance(msg_min)):
        llave_preg = f"q:{_clave_pregunta(coincidencia.group(1))[:90]}"
        if llave_preg not in respondidas:
            respondidas.append(llave_preg)

    return respondidas


def _ordenar_preguntas_pendientes(
    preguntas_crudas: list[str],
    respondidas: list[str],
    datos: dict,
    intencion: str,
) -> list[str]:
    vistas = set(respondidas or [])
    limpias = [str(p).strip() for p in (preguntas_crudas or []) if str(p).strip()]
    if not limpias:
        return []

    mapa_idx = (
        datos.get("_triage_idx") if isinstance(datos.get("_triage_idx"), dict) else {}
    )
    inicio = int(mapa_idx.get(intencion, 0) or 0) % len(limpias)
    rotadas = limpias[inicio:] + limpias[:inicio]

    pendientes: list[str] = []
    for pregunta in rotadas:
        llave = f"q:{_clave_pregunta(pregunta)[:90]}"
        if llave in vistas:
            continue
        pregunta_min = pregunta.lower()
        ya_cubierta = any(
            cat in vistas
            and datos.get(cat)
            and any(tok in pregunta_min for tok in palabras)
            for cat, palabras in FACT_TOKENS.items()
        )
        if not ya_cubierta:
            pendientes.append(pregunta)
    return pendientes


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
    datos_previos = dict(conv_state.get("collected_facts") or {})
    cultivo_previo = normalize_crop_name(datos_previos.get("cultivo"))
    if cultivo_previo in ("chile", "tomate"):
        datos_previos["cultivo"] = cultivo_previo
    datos = extract_facts(message, datos_previos)

    msg_norm = strip_accents(message or "")
    menciono_cultivo = bool(re.search(r"\b(chile|aji|jitomate|tomate)\b", msg_norm))

    cultivo_norm = normalize_crop_name(crop)
    if (
        not menciono_cultivo
        and not cultivo_previo
        and cultivo_norm in ("tomate", "chile")
    ):
        datos["cultivo"] = cultivo_norm

    respondidas = _detectar_preguntas_respondidas(
        history,
        message,
        conv_state.get("answered_triage", []),
        datos=datos,
    )

    intencion_previa = conv_state.get("active_intent")
    predicha = nlp_result.get("intent", "consulta_general")
    confianza = float(nlp_result.get("confidence", 0.0) or 0.0)
    msg_limpio = (message or "").strip().lower()

    # 1. Cambio de cultivo o reinicio de conversacion
    cambio = detect_crop_pivot(msg_limpio)
    if cambio is not None:
        if cambio in ("chile", "tomate"):
            nuevos_datos = extract_facts(message, {"cultivo": cambio})
            texto_cambio = (
                f"Entendido, cambiamos a **{cambio}**. "
                "Que sintomas notas (hojas, brotes, tallo o frutos) o quieres subir una foto en `/diagnose`?"
            )
            if len(nuevos_datos) > 1:
                resumen = ", ".join(
                    f"{k}: {v}" for k, v in nuevos_datos.items() if k != "cultivo"
                )
                texto_cambio = (
                    f"Entendido, cambiamos a **{cambio}** *(anote {resumen})*. "
                    "Que mas notas en el lote o quieres subir una foto en `/diagnose`?"
                )
        else:
            nuevos_datos = {}
            texto_cambio = (
                "Listo, reiniciamos el caso. Que cultivo estas revisando y que sintomas presenta?"
            )

        return {
            "intent": "consulta_general",
            "crop": cambio if cambio in ("chile", "tomate") else (cultivo_norm or "auto"),
            "confidence": 1.0,
            "needs_triage": True,
            "reply": texto_cambio,
            "citation": "Sin ficha registrada",
            "triage_questions": ["En que parte de la planta notas el problema?"],
            "facts": nuevos_datos,
            "answered_triage": [],
        }

    # 2. Mensaje fuera del tema agricola
    if is_offtopic(msg_limpio):
        cultivo_respaldo = datos.get("cultivo") or cultivo_norm or "auto"
        return {
            "intent": intencion_previa or "consulta_general",
            "crop": cultivo_respaldo,
            "confidence": confianza,
            "needs_triage": False,
            "reply": "Solo puedo ayudarte con consultas, triaje y manejo de **tomate** y **chile** (sintomas, fotos en `/diagnose` o referencias de manejo).",
            "citation": "Sin ficha registrada",
            "triage_questions": [],
            "facts": datos,
            "answered_triage": respondidas,
        }

    # 3. Cierre o agradecimiento
    if is_thanks_message(msg_limpio) and (intencion_previa or datos.get("cultivo")):
        if intencion_previa and intencion_previa != "consulta_general":
            ficha_prev = get_doc_by_id(intencion_previa) or {}
            nombre_es = resolve_disease_label(intencion_previa, ficha_prev)
            cita_prev = (
                ficha_prev.get("source")
                or nlp_result.get("citation")
                or "Sin ficha registrada"
            )
            cultivo_ant = (
                normalize_crop_name(ficha_prev.get("crop"))
                or datos.get("cultivo")
                or cultivo_norm
                or "auto"
            )
            texto_gracias = (
                f"De nada. Seguimos con la referencia de **{nombre_es}**; si notas "
                "cambios en tallos o frutos o quieres revisar otro lote, dime y lo vemos."
            )
        else:
            cultivo_ant = datos.get("cultivo") or cultivo_norm or "auto"
            txt_cultivo = (
                f" de **{cultivo_ant}**" if cultivo_ant in ("chile", "tomate") else ""
            )
            cita_prev = "Sin ficha registrada"
            texto_gracias = (
                f"De nada. Cuando quieras retomar el caso{txt_cultivo} o subir una foto en "
                "`/diagnose`, dime y continuamos."
            )

        return {
            "intent": intencion_previa or "consulta_general",
            "crop": cultivo_ant,
            "confidence": confianza,
            "needs_triage": False,
            "reply": texto_gracias,
            "citation": cita_prev,
            "triage_questions": [],
            "facts": datos,
            "answered_triage": respondidas,
        }

    msg_min = strip_accents(message or "")
    pregunta_tratamiento = any(
        p in msg_min
        for p in (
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
    pregunta_diferencial = any(
        p in msg_min for p in ("descart", "diferenc", "disting", "que es", "cual es")
    )
    pregunta_empeora = any(
        p in msg_min for p in ("empeora", "pasa si", "consecuencia", "grave", "pierdo")
    )
    es_seguimiento = pregunta_tratamiento or pregunta_diferencial or pregunta_empeora
    reporta_dano = bool(REGEX_PLAGA_O_DANO.search(msg_min))

    cultivo_intencion_prev = (
        normalize_crop_name((get_doc_by_id(intencion_previa) or {}).get("crop"))
        if intencion_previa and intencion_previa != "consulta_general"
        else ""
    )
    cultivo_activo = datos.get("cultivo") or cultivo_intencion_prev or None
    mismo_cultivo = (not datos.get("cultivo")) or (
        datos.get("cultivo") == cultivo_intencion_prev
    )
    id_explicito = match_explicit_disease(msg_limpio, cultivo_activo=cultivo_activo)

    conf_vision = float(vision_confidence or 0.0)
    umbral_hipotesis = min(confidence_threshold, 0.40)
    vision_baja_conf = bool(vision_label) and conf_vision < confidence_threshold

    if vision_label and conf_vision >= confidence_threshold:
        intencion = vision_label
        necesita_triaje = False
    elif (
        vision_label
        and conf_vision >= umbral_hipotesis
        and predicha == "consulta_general"
    ):
        intencion = vision_label
        necesita_triaje = True
    elif id_explicito and (
        predicha == "consulta_general" or confianza < 0.75 or id_explicito != predicha
    ):
        intencion = id_explicito
        necesita_triaje = False
    elif (
        intencion_previa
        and intencion_previa != "consulta_general"
        and predicha == "consulta_general"
        and (confianza < 0.60 or es_seguimiento or _es_respuesta_avance(msg_limpio))
        and mismo_cultivo
    ):
        intencion = intencion_previa
        necesita_triaje = bool(conv_state.get("needs_triage")) and not pregunta_tratamiento
    else:
        intencion = predicha
        necesita_triaje = bool(
            nlp_result.get("needs_triage", intencion == "consulta_general")
        )

    ficha = get_doc_by_id(intencion) or {}
    cultivo_ficha = normalize_crop_name(ficha.get("crop"))
    cultivo_dato = normalize_crop_name(datos.get("cultivo"))

    # Si salio sano pero el usuario reporta plaga o dano, abrimos triaje
    if str(intencion).endswith("_sano") and (reporta_dano or pregunta_tratamiento):
        necesita_triaje = True
        if reporta_dano and not id_explicito:
            intencion = "consulta_general"
            ficha = {}
            cultivo_ficha = ""

    es_chile = cultivo_dato == "chile" or (
        not cultivo_dato
        and (cultivo_ficha == "chile" or str(intencion).startswith("chile_"))
    )

    if (
        not es_chile
        and datos.get("posicion") == "hojas inferiores"
        and datos.get("patron") == "anillos concentricos"
        and intencion in ("consulta_general", "marchitez_por_fusarium")
    ):
        intencion = "tizon_temprano"
        ficha = get_doc_by_id(intencion) or {}
        cultivo_ficha = normalize_crop_name(ficha.get("crop"))
        es_chile = False
        necesita_triaje = False

    if intencion == "consulta_general" and cultivo_dato in ("chile", "tomate"):
        cultivo_resuelto = cultivo_dato
    else:
        cultivo_resuelto = (
            cultivo_dato
            or cultivo_ficha
            or ("chile" if es_chile else (cultivo_norm or "auto"))
        )

    cuerpo = (ficha.get("body") or nlp_result.get("reply") or "").strip()
    cita = ficha.get("source") or nlp_result.get("citation") or "Sin ficha registrada"
    preguntas_crudas = (
        ficha.get("triage_questions") or nlp_result.get("triage_questions") or []
    )

    nombre_es = resolve_disease_label(intencion, ficha, crop=cultivo_resuelto)
    rec = get_recommendation(intencion, crop=cultivo_resuelto) or {}
    ya_mostro_ficha = already_showed_full_doc(history, intencion, nombre_es)

    # Avanza el indice de preguntas si el usuario respondio un turno de triaje
    mapa_idx = (
        dict(datos.get("_triage_idx") or {})
        if isinstance(datos.get("_triage_idx"), dict)
        else {}
    )
    if preguntas_crudas and (
        _es_respuesta_avance(msg_limpio)
        or (intencion_previa == intencion and bool(conv_state.get("needs_triage")))
    ):
        idx_actual = int(mapa_idx.get(intencion, 0) or 0)
        mapa_idx[intencion] = (idx_actual + 1) % len(preguntas_crudas)
        datos["_triage_idx"] = mapa_idx

    pendientes = _ordenar_preguntas_pendientes(
        preguntas_crudas, respondidas, datos, intencion
    )

    if vision_baja_conf and pendientes and not pregunta_tratamiento:
        necesita_triaje = True

    datos_visibles = {k: v for k, v in datos.items() if not str(k).startswith("_")}
    nota_datos = ""
    if datos_visibles:
        partes = [f"{k}: {v}" for k, v in datos_visibles.items()]
        nota_datos = f" *(Datos anotados: {', '.join(partes)})*"

    if intencion == "consulta_general":
        if cultivo_resuelto == "chile":
            guia_chile, preg_chile = chile_symptom_guidance(msg_limpio)
            if guia_chile:
                lista_q = [preg_chile] if preg_chile else pendientes[:1]
                return {
                    "intent": "consulta_general",
                    "crop": "chile",
                    "confidence": confianza,
                    "needs_triage": True,
                    "reply": guia_chile,
                    "citation": "base_conocimiento/chile/",
                    "triage_questions": lista_q,
                    "facts": datos,
                    "answered_triage": respondidas,
                }

            respuesta = (
                f"Seguimos revisando tu planta de **chile**{nota_datos}. "
                "Indicame si ves manchas, insectos en el enves, enrollamiento o dano en fruto, "
                "o sube una foto en `/diagnose`."
            )
        elif cultivo_resuelto == "tomate":
            respuesta = (
                f"Seguimos acotando el caso en **tomate**{nota_datos}. "
                "Revisa si el dano esta en hojas bajas o brotes, si hay anillos, bordes amarillos o tallo oscurecido."
            )
        else:
            respuesta = (
                f"Seguimos acotando el caso{nota_datos}. "
                "Indicame si es **chile** o **tomate**, en que parte notas el dano y si hay manchas o insectos."
            )
        if pendientes:
            respuesta += f"\n\n**Pregunta para continuar:** {pendientes[0]}"

    elif pregunta_tratamiento or pregunta_empeora:
        secciones = extract_structured_sections(cuerpo)
        bloques = [f"### Guia de manejo — **{nombre_es}**{nota_datos}"]

        if str(intencion).endswith("_sano") and reporta_dano:
            bloques.append(
                "> Nota: la muestra se clasifico como sana, pero reportas dano/plagas; "
                "confirma primero el agente antes de aplicar insumos."
            )

        if pregunta_tratamiento:
            contexto = [
                f"- **{k}:** {secciones[k]}"
                for k in (
                    "Síntomas y signos",
                    "Diagnóstico diferencial",
                    "Condiciones predisponentes",
                )
                if secciones.get(k)
            ]
            if contexto:
                bloques.append("**1. Contexto del problema**\n" + "\n".join(contexto))

            pasos = [
                f"- **{lbl}:** {secciones[lbl]}"
                for lbl in (
                    "Saneamiento inmediato",
                    "Ambiente y cultivo",
                    "Alternativas preventivas / biológicas",
                    "Respaldo químico y rotación",
                )
                if secciones.get(lbl)
            ]
            if pasos:
                bloques.append("**2. Plan de accion escalonado**\n" + "\n".join(pasos))
            else:
                cultural = " ".join(rec.get("cultural_actions") or [])
                if cultural:
                    bloques.append(f"**2. Medidas culturales:** {cultural}")

            tabla_md = build_chemicals_compact(
                intencion, crop=cultivo_resuelto, is_chile=es_chile
            )
            if tabla_md:
                titulo_tabla = (
                    "Referencia quimica (COFEPRIS / INIFAP)"
                    if es_chile
                    else "Referencia historica (INTA)"
                )
                bloques.append(f"**3. {titulo_tabla}:**\n{tabla_md}")
            else:
                extras_chile = extract_chile_management_sections(cuerpo)
                if extras_chile:
                    bloques.extend(extras_chile)

            if secciones.get("Cuándo escalar"):
                bloques.append(f"**4. Cuando escalar:** {secciones['Cuándo escalar']}")

            nota_seguridad = rec.get("safety_note")
            if nota_seguridad:
                bloques.append(f"> {nota_seguridad}")
            elif cultivo_resuelto == "chile" and cita != "Sin ficha registrada":
                bloques.append(
                    f"> Verificar registro fitosanitario, etiqueta/marbete local, EPP y carencia ({cita})."
                )

        if pregunta_empeora:
            extra = secciones.get("Cuándo escalar") or (
                "avanza el dano a tejido sano, tallos o frutos y cae el rendimiento."
            )
            bloques.append(f"**Si empeora:** {extra}")

        respuesta = "\n\n".join(bloques)

    elif necesita_triaje and pendientes:
        nota_conf = (
            f" ({round(conf_vision * 100)}% · hipotesis)" if vision_baja_conf else ""
        )
        respuesta = (
            f"Hipotesis en revision: **{nombre_es}**{nota_conf}{nota_datos}.\n\n"
            f"**Pregunta para continuar:** {pendientes[0]}"
        )

    elif ya_mostro_ficha and not pendientes:
        respuesta = (
            f"Seguimos con **{nombre_es}**{nota_datos}. Si quieres ver dosis, tiempos de carencia "
            "o que pasa si no se controla, indicalo y te lo detallo."
        )

    else:
        nota_agente = f" (*{ficha['agent']}*)" if ficha.get("agent") else ""
        intro = (
            f"La hipotesis mas compatible es **{nombre_es}**{nota_agente}{nota_datos} "
            "(orientacion local; no sustituye diagnostico de laboratorio)."
        )
        respuesta = f"{intro}\n\n{cuerpo}".strip() if not ya_mostro_ficha else intro
        if pendientes:
            respuesta += f"\n\n**Pregunta para continuar:** {pendientes[0]}"

    return {
        "intent": intencion,
        "crop": cultivo_resuelto,
        "confidence": confianza,
        "needs_triage": necesita_triaje or bool(pendientes and vision_baja_conf),
        "reply": respuesta,
        "citation": cita,
        "triage_questions": pendientes,
        "facts": datos,
        "answered_triage": respondidas,
    }
