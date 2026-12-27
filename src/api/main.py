import io
import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from src.api.session import (
    conversation_memory,
    resolve_optional_user,
    router as session,
)
from src.conversation.composer import compose_turn
from src.nlp.predictor import NLPPredictor
from src.triage.rag import get_doc_by_id
from src.vision.gradcam import gradcam_overlay_png_base64
from src.vision.predictor import VisionPredictor

ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png"}
ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}
MAX_BYTES = 5 * 1024 * 1024  # 5 MB

CARPETA_RAIZ = Path(__file__).resolve().parents[2]
CARPETA_VISION_CHILE = CARPETA_RAIZ / "models/vision_chile"

app = FastAPI(title="PlantAI API", version="0.2.0")
app.include_router(session)
predictor = NLPPredictor()
vision_predictor = VisionPredictor()
modelo_vision_chile = VisionPredictor(
    weights_path=CARPETA_VISION_CHILE / "vision_best.pth",
    config_path=CARPETA_VISION_CHILE / "vision_config.json",
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    vision_label: str | None = None
    vision_confidence: float | None = None
    conversation_id: int | None = None
    history: list[dict] = Field(default_factory=list)
    crop: str = "auto"


def _normalize_crop(crop: str | None) -> str:
    raw = (crop or "auto").strip().lower()
    if raw == "jitomate":
        return "tomate"
    if raw in ("chile", "tomate"):
        return raw
    return "auto"


def _validate_image_upload(file: UploadFile, data: bytes) -> None:
    ext = Path(file.filename or "").suffix.lower()
    content_type = (file.content_type or "").lower()
    if ext not in ALLOWED_EXTS and content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Formato no soportado. Usa JPG, JPEG o PNG.",
        )
    if not data or len(data) > MAX_BYTES:
        raise HTTPException(
            status_code=400,
            detail="El archivo está vacío o supera el límite de 5 MB.",
        )


def _resolve_class_idx(
    predictor_obj: VisionPredictor, vision_result: dict
) -> int | None:
    for key in ("class_idx", "pred_idx", "label_idx"):
        if vision_result.get(key) is not None:
            return int(vision_result[key])
    label = vision_result.get("label")
    classes = getattr(predictor_obj, "classes", None)
    if isinstance(classes, list) and label in classes:
        return int(classes.index(label))
    idx_map = getattr(predictor_obj, "label_to_idx", None) or getattr(
        predictor_obj, "class_to_idx", None
    )
    if isinstance(idx_map, dict) and label in idx_map:
        return int(idx_map[label])
    return None


def _build_gradcam_payload(
    predictor_obj: VisionPredictor,
    image_bytes: bytes,
    vision_result: dict,
) -> tuple[str | None, str | None]:
    model = (
        getattr(predictor_obj, "model", None)
        or getattr(predictor_obj, "_model", None)
        or getattr(predictor_obj, "net", None)
    )
    class_idx = _resolve_class_idx(predictor_obj, vision_result)
    if model is None or class_idx is None:
        return (
            None,
            "Grad-CAM no disponible: falta exponer el modelo o class_idx en VisionPredictor.",
        )
    try:
        pil_rgb = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        rgb_arr = np.asarray(pil_rgb, dtype=np.uint8)
        img_size = int(getattr(predictor_obj, "img_size", 224))
        b64_png = gradcam_overlay_png_base64(
            rgb_arr,
            model,
            class_idx,
            input_size=(img_size, img_size),
        )
        return f"data:image/png;base64,{b64_png}", None
    except Exception as exc:
        return None, f"No se pudo generar Grad-CAM: {exc}"


def _resolve_vision_threshold(crop: str | None, effective_crop: str) -> float:
    active_crop = _normalize_crop(
        crop if _normalize_crop(crop) != "auto" else effective_crop
    )
    if active_crop == "chile" and modelo_vision_chile.ready:
        return float(getattr(modelo_vision_chile, "confidence_threshold", 0.70))
    return float(getattr(vision_predictor, "confidence_threshold", 0.70))


def _run_chat_turn(req: ChatRequest, authorization: str | None = None) -> dict:
    username = resolve_optional_user(authorization)

    conv = None
    history_rows = list(req.history or [])
    if username:
        conv = conversation_memory.ensure_conversation(
            username,
            conversation_id=req.conversation_id,
            seed_title=req.message,
        )
        history_rows = conversation_memory.get_messages(username, conv["id"], limit=12)

    req_crop = _normalize_crop(req.crop)
    state_crop = _normalize_crop((conv or {}).get("crop"))
    effective_crop = req_crop if req_crop != "auto" else state_crop

    nlp_result = predictor.predict(req.message, crop=effective_crop)
    threshold = _resolve_vision_threshold(req_crop, effective_crop)

    composed = compose_turn(
        message=req.message,
        nlp_result=nlp_result,
        conv_state=conv or {},
        history=history_rows,
        vision_label=req.vision_label,
        vision_confidence=req.vision_confidence,
        confidence_threshold=threshold,
        crop=req_crop,
    )

    final_intent = composed["intent"]
    final_crop = (
        _normalize_crop(composed["crop"])
        if composed["crop"] != "auto"
        else effective_crop
    )
    final_reply = composed["reply"]
    final_citation = composed["citation"]
    final_needs_triage = bool(composed["needs_triage"])
    final_triage_questions = list(composed["triage_questions"] or [])
    final_confidence = composed["confidence"]
    facts_to_save = dict(composed.get("facts") or {})
    vision_context = None

    if req.vision_label is not None:
        vision_conf = float(req.vision_confidence or 0.0)
        vision_context = {
            "label": req.vision_label,
            "confidence": req.vision_confidence,
        }
        doc = get_doc_by_id(req.vision_label) or {}
        doc_crop = _normalize_crop(doc.get("crop"))
        if req_crop in ("chile", "tomate"):
            final_crop = req_crop
        elif doc_crop != "auto":
            final_crop = doc_crop

        if final_crop in ("chile", "tomate"):
            facts_to_save["cultivo"] = final_crop

        if (
            nlp_result.get("intent") == "consulta_general"
            or nlp_result.get("confidence", 0.0) < 0.45
        ):
            nombre_doc = doc.get("disease") or req.vision_label
            final_intent = req.vision_label
            final_citation = doc.get("source", final_citation)
            final_confidence = vision_conf

            if vision_conf >= threshold:
                final_reply = doc.get("body", final_reply)
                final_needs_triage = False
                final_triage_questions = []
            else:
                porcentaje = round(vision_conf * 100)
                preguntas_doc = [
                    str(q).strip()
                    for q in (doc.get("triage_questions") or [])
                    if str(q).strip()
                ]
                if preguntas_doc:
                    final_triage_questions = preguntas_doc
                primera_q = (
                    final_triage_questions[0]
                    if final_triage_questions
                    else "¿En qué parte de la planta notas el problema?"
                )
                final_reply = (
                    f"Hipótesis en revisión: **{nombre_doc}** ({porcentaje}% · *{final_crop}*).\n\n"
                    f"**Pregunta para continuar:** {primera_q}"
                )
                final_needs_triage = True

    result = {
        **nlp_result,
        "intent": final_intent,
        "crop": final_crop,
        "reply": final_reply,
        "citation": final_citation,
        "needs_triage": final_needs_triage,
        "triage_questions": final_triage_questions,
        "facts": facts_to_save,
        "conversation_id": conv["id"] if conv else None,
        "confidence": final_confidence,
    }
    if vision_context is not None:
        result["vision_context"] = vision_context
    result.pop("suggested_intent", None)

    if username and conv:
        conversation_memory.append_message(
            username,
            conv["id"],
            "user",
            req.message,
            intent=nlp_result.get("intent"),
        )
        conversation_memory.append_message(
            username,
            conv["id"],
            "assistant",
            result["reply"],
            intent=result["intent"],
            citation=result["citation"],
        )
        try:
            conversation_memory.update_state(
                username,
                conv["id"],
                active_intent=result["intent"],
                confidence=final_confidence,
                answered_questions=composed["answered_triage"],
                facts=facts_to_save,
                crop=final_crop,
                needs_triage=final_needs_triage,
                title=req.message if not history_rows else None,
            )
        except TypeError:
            conversation_memory.update_state(
                username,
                conv["id"],
                active_intent=result["intent"],
                confidence=final_confidence,
                answered_questions=composed["answered_triage"],
                facts=facts_to_save,
                title=req.message if not history_rows else None,
            )

    return result


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "module": "plantai_api",
        "vision_ready": vision_predictor.ready,
        "vision_error": getattr(vision_predictor, "error", None),
        "vision_chile_ready": modelo_vision_chile.ready,
        "vision_chile_error": getattr(modelo_vision_chile, "error", None),
    }


@app.post("/chat")
def chat(req: ChatRequest, authorization: str | None = Header(default=None)) -> dict:
    return _run_chat_turn(req, authorization)


@app.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> StreamingResponse:
    result = _run_chat_turn(req, authorization)
    reply_text = result.get("reply", "")

    async def event_generator():
        chunk_size = 48
        for idx in range(0, len(reply_text), chunk_size):
            if await request.is_disconnected():
                break
            payload = json.dumps(
                {"delta": reply_text[idx : idx + chunk_size]}, ensure_ascii=False
            )
            yield f"event: delta\ndata: {payload}\n\n"

        done_payload = json.dumps(
            {
                "conversation_id": result.get("conversation_id"),
                "intent": result.get("intent"),
                "crop": result.get("crop"),
                "confidence": result.get("confidence"),
                "citation": result.get("citation"),
                "needs_triage": result.get("needs_triage", False),
                "triage_questions": result.get("triage_questions", []),
                "facts": result.get("facts", {}),
            },
            ensure_ascii=False,
        )
        yield f"event: done\ndata: {done_payload}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/diagnose")
async def diagnose(
    file: UploadFile = File(...),
    message: str = Form("Diagnóstico visual de la muestra enviada"),
    conversation_id: int | None = Form(default=None),
    authorization: str | None = Header(default=None),
    crop: str = Form("auto"),
    include_gradcam: bool = Form(True),
) -> dict:
    image_bytes = await file.read()
    _validate_image_upload(file, image_bytes)

    cultivo_pedido = _normalize_crop(crop)

    if cultivo_pedido == "chile":
        modelo_activo = modelo_vision_chile
        carpeta_modelo = "models/vision_chile/"
        cultivo_resuelto = "chile"
        if not modelo_activo.ready:
            raise HTTPException(
                status_code=503,
                detail=f"Modelo de visión (chile) no disponible. Coloca vision_best.pth y vision_config.json en {carpeta_modelo}.",
            )
        try:
            vision_result = modelo_activo.predict_bytes(
                image_bytes, include_heatmap=False
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elif cultivo_pedido == "tomate":
        modelo_activo = vision_predictor
        carpeta_modelo = "models/vision/"
        cultivo_resuelto = "tomate"
        if not modelo_activo.ready:
            raise HTTPException(
                status_code=503,
                detail=f"Modelo de visión (tomate) no disponible. Coloca vision_best.pth y vision_config.json en {carpeta_modelo}.",
            )
        try:
            vision_result = modelo_activo.predict_bytes(
                image_bytes, include_heatmap=False
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        res_tomate = (
            vision_predictor.predict_bytes(image_bytes, include_heatmap=False)
            if vision_predictor.ready
            else None
        )
        res_chile = (
            modelo_vision_chile.predict_bytes(image_bytes, include_heatmap=False)
            if modelo_vision_chile.ready
            else None
        )
        if not res_tomate and not res_chile:
            raise HTTPException(
                status_code=503,
                detail="Ningún modelo de visión está disponible.",
            )
        conf_chile = float((res_chile or {}).get("confidence", 0.0))
        conf_tomate = float((res_tomate or {}).get("confidence", 0.0))
        if res_chile and (not res_tomate or conf_chile > conf_tomate):
            modelo_activo = modelo_vision_chile
            cultivo_resuelto = "chile"
            vision_result = res_chile
        else:
            modelo_activo = vision_predictor
            cultivo_resuelto = "tomate"
            vision_result = res_tomate

    chat_result = _run_chat_turn(
        ChatRequest(
            message=message,
            conversation_id=conversation_id,
            vision_label=vision_result["label"],
            vision_confidence=vision_result["confidence"],
            crop=cultivo_resuelto,
        ),
        authorization=authorization,
    )
    chat_result["crop"] = cultivo_resuelto

    gradcam_uri = None
    gradcam_warning = None
    if include_gradcam:
        gradcam_uri, gradcam_warning = _build_gradcam_payload(
            modelo_activo, image_bytes, vision_result
        )

    return {
        "filename": file.filename,
        "crop": cultivo_resuelto,
        "vision": vision_result,
        "diagnosis": chat_result,
        "gradcam_base64": gradcam_uri,
        "gradcam_warning": gradcam_warning,
    }


WEB_DIR = Path(__file__).resolve().parents[2] / "web"
if WEB_DIR.exists():
    app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
