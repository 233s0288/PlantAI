import io
from pathlib import Path

import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image

from src.vision.gradcam import gradcam_overlay_png_base64
from src.vision.predictor import VisionPredictor

TIPOS_PERMITIDOS = {"image/jpeg", "image/jpg", "image/png"}
EXTENSIONES_PERMITIDAS = {".jpg", ".jpeg", ".png"}
LIMITE_BYTES = 5 * 1024 * 1024  # 5 MB


def normalizar_cultivo(cultivo: str | None) -> str:
    texto = (cultivo or "auto").strip().lower()
    if texto == "jitomate":
        return "tomate"
    if texto in ("chile", "tomate"):
        return texto
    return "auto"


class ServicioDiagnostico:
    """Agrupa la validacion de fotos, seleccion de modelo y mapa Grad-CAM."""

    def __init__(
        self, modelo_tomate: VisionPredictor, modelo_chile: VisionPredictor
    ) -> None:
        self.modelo_tomate = modelo_tomate
        self.modelo_chile = modelo_chile

    def validar_imagen(self, archivo: UploadFile, datos: bytes) -> None:
        extension = Path(archivo.filename or "").suffix.lower()
        tipo = (archivo.content_type or "").lower()
        if extension not in EXTENSIONES_PERMITIDAS and tipo not in TIPOS_PERMITIDOS:
            raise HTTPException(
                status_code=400,
                detail="Formato no soportado. Usa JPG, JPEG o PNG.",
            )
        if not datos or len(datos) > LIMITE_BYTES:
            raise HTTPException(
                status_code=400,
                detail="El archivo esta vacio o supera el limite de 5 MB.",
            )

    def obtener_umbral(self, cultivo: str | None, cultivo_efectivo: str) -> float:
        pedido = normalizar_cultivo(cultivo)
        activo = pedido if pedido != "auto" else normalizar_cultivo(cultivo_efectivo)
        if activo == "chile" and self.modelo_chile.ready:
            return float(getattr(self.modelo_chile, "confidence_threshold", 0.70))
        return float(getattr(self.modelo_tomate, "confidence_threshold", 0.70))

    def _predecir_con_modelo(
        self, modelo: VisionPredictor, datos_imagen: bytes, nombre: str, carpeta: str
    ) -> dict:
        if not modelo.ready:
            raise HTTPException(
                status_code=503,
                detail=f"Modelo de vision ({nombre}) no disponible en {carpeta}.",
            )
        try:
            return modelo.predict_bytes(datos_imagen, include_heatmap=False)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def analizar(
        self, datos_imagen: bytes, cultivo: str
    ) -> tuple[VisionPredictor, str, dict]:
        pedido = normalizar_cultivo(cultivo)

        if pedido == "chile":
            resultado = self._predecir_con_modelo(
                self.modelo_chile, datos_imagen, "chile", "modelos/vision_chile/"
            )
            return self.modelo_chile, "chile", resultado

        if pedido == "tomate":
            resultado = self._predecir_con_modelo(
                self.modelo_tomate, datos_imagen, "tomate", "modelos/vision/"
            )
            return self.modelo_tomate, "tomate", resultado

        # Modo automatico: prueba los modelos listos y elige el de mayor confianza
        res_tomate = (
            self.modelo_tomate.predict_bytes(datos_imagen, include_heatmap=False)
            if self.modelo_tomate.ready
            else None
        )
        res_chile = (
            self.modelo_chile.predict_bytes(datos_imagen, include_heatmap=False)
            if self.modelo_chile.ready
            else None
        )
        if not res_tomate and not res_chile:
            raise HTTPException(
                status_code=503,
                detail="Ningun modelo de vision esta disponible.",
            )

        conf_chile = float((res_chile or {}).get("confidence", 0.0))
        conf_tomate = float((res_tomate or {}).get("confidence", 0.0))
        if res_chile and (not res_tomate or conf_chile > conf_tomate):
            return self.modelo_chile, "chile", res_chile
        return self.modelo_tomate, "tomate", res_tomate

    @staticmethod
    def _buscar_indice_clase(
        modelo_vision: VisionPredictor, resultado_vision: dict
    ) -> int | None:
        for llave in ("class_idx", "pred_idx", "label_idx"):
            if resultado_vision.get(llave) is not None:
                return int(resultado_vision[llave])
        etiqueta = resultado_vision.get("label")
        clases = getattr(modelo_vision, "classes", None)
        if isinstance(clases, list) and etiqueta in clases:
            return int(clases.index(etiqueta))
        return None

    def generar_gradcam(
        self,
        modelo_vision: VisionPredictor,
        datos_imagen: bytes,
        resultado_vision: dict,
    ) -> tuple[str | None, str | None]:
        red = getattr(modelo_vision, "model", None)
        indice = self._buscar_indice_clase(modelo_vision, resultado_vision)
        if red is None or indice is None:
            return None, "Grad-CAM no disponible: falta el modelo o indice de clase."
        try:
            foto = Image.open(io.BytesIO(datos_imagen)).convert("RGB")
            arreglo = np.asarray(foto, dtype=np.uint8)
            tamano = int(getattr(modelo_vision, "img_size", 224))
            png_b64 = gradcam_overlay_png_base64(
                arreglo, red, indice, input_size=(tamano, tamano)
            )
            return f"data:image/png;base64,{png_b64}", None
        except Exception as exc:
            return None, f"No se pudo generar Grad-CAM: {exc}"
