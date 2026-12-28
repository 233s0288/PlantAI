import json
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.api.servicio_chat import ServicioChat
from src.api.servicio_diagnostico import ServicioDiagnostico
from src.api.session import (
    conversation_memory,
    resolve_optional_user,
    router as session,
)
from src.nlp.predictor import NLPPredictor
from src.vision.predictor import VisionPredictor

CARPETA_RAIZ = Path(__file__).resolve().parents[2]
CARPETA_VISION_CHILE = CARPETA_RAIZ / "modelos/vision_chile"
CARPETA_WEB = CARPETA_RAIZ / "web"

app = FastAPI(title="PlantAI API", version="0.2.0")
app.include_router(session)

predictor = NLPPredictor()
vision_predictor = VisionPredictor()
modelo_vision_chile = VisionPredictor(
    weights_path=CARPETA_VISION_CHILE / "vision_best.pth",
    config_path=CARPETA_VISION_CHILE / "vision_config.json",
)

servicio_diagnostico = ServicioDiagnostico(vision_predictor, modelo_vision_chile)
servicio_chat = ServicioChat(
    predictor, conversation_memory, resolve_optional_user, servicio_diagnostico
)

# Alias por compatibilidad con pruebas anteriores
_build_gradcam_payload = servicio_diagnostico.generar_gradcam


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    vision_label: str | None = None
    vision_confidence: float | None = None
    conversation_id: int | None = None
    history: list[dict] = Field(default_factory=list)
    crop: str = "auto"


def _run_chat_turn(req: ChatRequest, authorization: str | None = None) -> dict:
    return servicio_chat.procesar_turno(req, authorization)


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
    return servicio_chat.procesar_turno(req, authorization)


@app.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> StreamingResponse:
    resultado = servicio_chat.procesar_turno(req, authorization)
    texto_respuesta = resultado.get("reply", "")

    async def generar_eventos():
        tamano_trozo = 48
        for idx in range(0, len(texto_respuesta), tamano_trozo):
            if await request.is_disconnected():
                break
            paquete = json.dumps(
                {"delta": texto_respuesta[idx : idx + tamano_trozo]},
                ensure_ascii=False,
            )
            yield f"event: delta\ndata: {paquete}\n\n"

        final = json.dumps(
            {
                "conversation_id": resultado.get("conversation_id"),
                "intent": resultado.get("intent"),
                "crop": resultado.get("crop"),
                "confidence": resultado.get("confidence"),
                "citation": resultado.get("citation"),
                "needs_triage": resultado.get("needs_triage", False),
                "triage_questions": resultado.get("triage_questions", []),
                "facts": resultado.get("facts", {}),
            },
            ensure_ascii=False,
        )
        yield f"event: done\ndata: {final}\n\n"

    return StreamingResponse(generar_eventos(), media_type="text/event-stream")


@app.post("/diagnose")
async def diagnose(
    file: UploadFile = File(...),
    message: str = Form("Diagnostico visual de la muestra enviada"),
    conversation_id: int | None = Form(default=None),
    authorization: str | None = Header(default=None),
    crop: str = Form("auto"),
    include_gradcam: bool = Form(True),
) -> dict:
    datos_imagen = await file.read()
    servicio_diagnostico.validar_imagen(file, datos_imagen)

    modelo_activo, cultivo_resuelto, res_vision = servicio_diagnostico.analizar(
        datos_imagen, crop
    )

    res_chat = servicio_chat.procesar_turno(
        ChatRequest(
            message=message,
            conversation_id=conversation_id,
            vision_label=res_vision["label"],
            vision_confidence=res_vision["confidence"],
            crop=cultivo_resuelto,
        ),
        authorization=authorization,
    )
    res_chat["crop"] = cultivo_resuelto

    gradcam_uri = None
    gradcam_warning = None
    if include_gradcam:
        gradcam_uri, gradcam_warning = servicio_diagnostico.generar_gradcam(
            modelo_activo, datos_imagen, res_vision
        )

    return {
        "filename": file.filename,
        "crop": cultivo_resuelto,
        "vision": res_vision,
        "diagnosis": res_chat,
        "gradcam_base64": gradcam_uri,
        "gradcam_warning": gradcam_warning,
    }


if CARPETA_WEB.exists():
    app.mount("/web", StaticFiles(directory=CARPETA_WEB), name="web")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(CARPETA_WEB / "index.html")
