from pathlib import Path
import joblib
from src.triage.rag import get_doc_by_id

MODEL_PATH = Path(__file__).resolve().parents[2] / "models/nlp/nlp_intent_model.joblib"


class NLPPredictor:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model = joblib.load(model_path)

    def predict(
        self,
        message: str,
        threshold: float = 0.45,
        crop: str | None = None,
    ) -> dict:
        clean = (message or "").strip()
        if not clean:
            doc = get_doc_by_id("consulta_general")
            return {
                "intent": "consulta_general",
                "confidence": 0.0,
                "needs_triage": True,
                "reply": doc.get("body", ""),
                "triage_questions": doc.get("triage_questions", []),
                "citation": doc.get("source", ""),
            }

        probs = self.model.predict_proba([clean])[0]
        classes = self.model.classes_
        crop_norm = (crop or "").strip().lower()

        valid_indices = list(range(len(classes)))
        if crop_norm == "chile":
            valid_indices = [
                i for i, c in enumerate(classes)
                if str(c).startswith("chile_") or str(c) == "consulta_general"
            ]
        elif crop_norm == "tomate":
            valid_indices = [
                i for i, c in enumerate(classes)
                if not str(c).startswith("chile_")
            ]

        if not valid_indices:
            valid_indices = list(range(len(classes)))

        idx = max(valid_indices, key=lambda i: probs[i])
        predicted_intent = str(classes[idx])
        confidence = round(float(probs[idx]), 4)

        needs_triage = confidence < threshold or predicted_intent == "consulta_general"
        effective_intent = "consulta_general" if needs_triage else predicted_intent
        doc = get_doc_by_id(effective_intent)

        payload = {
            "intent": effective_intent,
            "confidence": confidence,
            "needs_triage": needs_triage,
            "reply": doc.get("body", ""),
            "triage_questions": doc.get("triage_questions", []) if needs_triage else [],
            "citation": doc.get("source", ""),
        }
        if effective_intent != predicted_intent:
            payload["suggested_intent"] = predicted_intent
        return payload