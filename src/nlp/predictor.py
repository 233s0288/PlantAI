from pathlib import Path
import joblib
from src.triaje.rag import get_doc_by_id

RUTA_MODELO = Path(__file__).resolve().parents[2] / "modelos/nlp/nlp_intent_model.joblib"


class NLPPredictor:
    """Clasifica el mensaje del usuario y busca su ficha en la base de conocimiento."""

    def __init__(self, model_path: Path = RUTA_MODELO) -> None:
        self.model = joblib.load(model_path)

    def predict(
        self,
        message: str,
        threshold: float = 0.45,
        crop: str | None = None,
    ) -> dict:
        texto = (message or "").strip()
        if not texto:
            ficha = get_doc_by_id("consulta_general")
            return {
                "intent": "consulta_general",
                "confidence": 0.0,
                "needs_triage": True,
                "reply": ficha.get("body", ""),
                "triage_questions": ficha.get("triage_questions", []),
                "citation": ficha.get("source", ""),
            }

        probabilidades = self.model.predict_proba([texto])[0]
        clases = self.model.classes_
        cultivo = (crop or "").strip().lower()

        indices_validos = list(range(len(clases)))
        if cultivo == "chile":
            indices_validos = [
                i
                for i, c in enumerate(clases)
                if str(c).startswith("chile_") or str(c) == "consulta_general"
            ]
        elif cultivo == "tomate":
            indices_validos = [
                i for i, c in enumerate(clases) if not str(c).startswith("chile_")
            ]

        if not indices_validos:
            indices_validos = list(range(len(clases)))

        mejor_idx = max(indices_validos, key=lambda i: probabilidades[i])
        intencion_predicha = str(clases[mejor_idx])
        confianza = round(float(probabilidades[mejor_idx]), 4)

        necesita_triaje = confianza < threshold or intencion_predicha == "consulta_general"
        intencion_final = "consulta_general" if necesita_triaje else intencion_predicha
        ficha = get_doc_by_id(intencion_final)

        respuesta = {
            "intent": intencion_final,
            "confidence": confianza,
            "needs_triage": necesita_triaje,
            "reply": ficha.get("body", ""),
            "triage_questions": ficha.get("triage_questions", [])
            if necesita_triaje
            else [],
            "citation": ficha.get("source", ""),
        }
        if intencion_final != intencion_predicha:
            respuesta["suggested_intent"] = intencion_predicha
        return respuesta
