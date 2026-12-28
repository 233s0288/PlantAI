from src.api.servicio_diagnostico import ServicioDiagnostico, normalizar_cultivo
from src.conversation.composer import compose_turn
from src.triage.rag import get_doc_by_id


class ServicioChat:
    """Maneja los turnos del chatbot, triaje por imagen y guardado en memoria."""

    def __init__(
        self,
        modelo_nlp,
        memoria_chat,
        resolver_usuario,
        servicio_diagnostico: ServicioDiagnostico,
    ) -> None:
        self.modelo_nlp = modelo_nlp
        self.memoria_chat = memoria_chat
        self.resolver_usuario = resolver_usuario
        self.servicio_diagnostico = servicio_diagnostico

    def procesar_turno(self, peticion, authorization: str | None = None) -> dict:
        usuario = self.resolver_usuario(authorization)
        conversacion = None
        historial = list(peticion.history or [])

        if usuario:
            conversacion = self.memoria_chat.ensure_conversation(
                usuario,
                conversation_id=peticion.conversation_id,
                seed_title=peticion.message,
            )
            historial = self.memoria_chat.get_messages(
                usuario, conversacion["id"], limit=12
            )

        cultivo_pedido = normalizar_cultivo(peticion.crop)
        cultivo_estado = normalizar_cultivo((conversacion or {}).get("crop"))
        cultivo_efectivo = cultivo_pedido if cultivo_pedido != "auto" else cultivo_estado

        res_nlp = self.modelo_nlp.predict(peticion.message, crop=cultivo_efectivo)
        umbral = self.servicio_diagnostico.obtener_umbral(
            cultivo_pedido, cultivo_efectivo
        )

        compuesto = compose_turn(
            message=peticion.message,
            nlp_result=res_nlp,
            conv_state=conversacion or {},
            history=historial,
            vision_label=peticion.vision_label,
            vision_confidence=peticion.vision_confidence,
            confidence_threshold=umbral,
            crop=cultivo_pedido,
        )

        intencion_final = compuesto["intent"]
        cultivo_final = (
            normalizar_cultivo(compuesto["crop"])
            if compuesto["crop"] != "auto"
            else cultivo_efectivo
        )
        respuesta_final = compuesto["reply"]
        cita_final = compuesto["citation"]
        necesita_triaje = bool(compuesto["needs_triage"])
        preguntas_triaje = list(compuesto["triage_questions"] or [])
        confianza_final = compuesto["confidence"]
        datos_guardar = dict(compuesto.get("facts") or {})
        contexto_vision = None

        if peticion.vision_label is not None:
            conf_vision = float(peticion.vision_confidence or 0.0)
            contexto_vision = {
                "label": peticion.vision_label,
                "confidence": peticion.vision_confidence,
            }
            ficha = get_doc_by_id(peticion.vision_label) or {}
            cultivo_ficha = normalizar_cultivo(ficha.get("crop"))
            if cultivo_pedido in ("chile", "tomate"):
                cultivo_final = cultivo_pedido
            elif cultivo_ficha != "auto":
                cultivo_final = cultivo_ficha

            if cultivo_final in ("chile", "tomate"):
                datos_guardar["cultivo"] = cultivo_final

            if (
                res_nlp.get("intent") == "consulta_general"
                or res_nlp.get("confidence", 0.0) < 0.45
            ):
                nombre_ficha = ficha.get("disease") or peticion.vision_label
                intencion_final = peticion.vision_label
                cita_final = ficha.get("source", cita_final)
                confianza_final = conf_vision

                if conf_vision >= umbral:
                    respuesta_final = ficha.get("body", respuesta_final)
                    necesita_triaje = False
                    preguntas_triaje = []
                else:
                    porcentaje = round(conf_vision * 100)
                    preguntas_ficha = [
                        str(q).strip()
                        for q in (ficha.get("triage_questions") or [])
                        if str(q).strip()
                    ]
                    if preguntas_ficha:
                        preguntas_triaje = preguntas_ficha
                    primera = (
                        preguntas_triaje[0]
                        if preguntas_triaje
                        else "En que parte de la planta notas el problema?"
                    )
                    respuesta_final = (
                        f"Hipotesis en revision: **{nombre_ficha}** ({porcentaje}% · *{cultivo_final}*).\n\n"
                        f"**Pregunta para continuar:** {primera}"
                    )
                    necesita_triaje = True

        resultado = {
            **res_nlp,
            "intent": intencion_final,
            "crop": cultivo_final,
            "reply": respuesta_final,
            "citation": cita_final,
            "needs_triage": necesita_triaje,
            "triage_questions": preguntas_triaje,
            "facts": datos_guardar,
            "conversation_id": conversacion["id"] if conversacion else None,
            "confidence": confianza_final,
        }
        if contexto_vision is not None:
            resultado["vision_context"] = contexto_vision
        resultado.pop("suggested_intent", None)

        if usuario and conversacion:
            self._guardar_turno(
                usuario,
                conversacion["id"],
                peticion.message,
                res_nlp.get("intent"),
                resultado,
                compuesto["answered_triage"],
                historial,
            )

        return resultado

    def _guardar_turno(
        self,
        usuario: str,
        id_conv: int,
        mensaje_usuario: str,
        intencion_usuario: str | None,
        resultado: dict,
        respondidas: list[str],
        historial: list[dict],
    ) -> None:
        self.memoria_chat.append_message(
            usuario, id_conv, "user", mensaje_usuario, intent=intencion_usuario
        )
        self.memoria_chat.append_message(
            usuario,
            id_conv,
            "assistant",
            resultado["reply"],
            intent=resultado["intent"],
            citation=resultado["citation"],
        )
        try:
            self.memoria_chat.update_state(
                usuario,
                id_conv,
                active_intent=resultado["intent"],
                confidence=resultado["confidence"],
                answered_questions=respondidas,
                facts=resultado["facts"],
                crop=resultado["crop"],
                needs_triage=resultado["needs_triage"],
                title=mensaje_usuario if not historial else None,
            )
        except TypeError:
            self.memoria_chat.update_state(
                usuario,
                id_conv,
                active_intent=resultado["intent"],
                confidence=resultado["confidence"],
                answered_questions=respondidas,
                facts=resultado["facts"],
                title=mensaje_usuario if not historial else None,
            )
