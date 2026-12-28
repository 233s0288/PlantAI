import json
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError

from src.vision.datos import GestorDatosVision
from src.vision.mapa_calor import GeneradorMapaCalor
from src.vision.modelos import ConstructorModelo

CARPETA_RAIZ = Path(__file__).resolve().parents[2]
CARPETA_VISION = CARPETA_RAIZ / "modelos/vision"
RUTA_PESOS = CARPETA_VISION / "vision_best.pth"
RUTA_CONFIG = CARPETA_VISION / "vision_config.json"


class VisionPredictor:
    """Carga un modelo de vision entrenado y predice enfermedades por imagen."""

    def __init__(
        self,
        weights_path: Path = RUTA_PESOS,
        config_path: Path = RUTA_CONFIG,
        confidence_threshold: float = 0.70,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.config_path = Path(config_path)
        self.confidence_threshold = confidence_threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: nn.Module | None = None
        self.classes: list[str] = []
        self.arch: str = "mobilenet_v3_small"
        self.img_size: int = 224
        self.ready: bool = False
        self.error: str | None = None
        self.reload()

    def reload(self) -> None:
        self.model = None
        self.classes = []
        self.ready = False
        self.error = None

        if not self.weights_path.exists() or not self.config_path.exists():
            self.error = "Faltan vision_best.pth o vision_config.json"
            return

        try:
            config = json.loads(self.config_path.read_text(encoding="utf-8"))
            clases = config.get("classes", [])
            if not isinstance(clases, list) or len(clases) < 2:
                raise ValueError("vision_config.json debe tener al menos 2 clases.")

            arquitectura = str(config.get("arch", "mobilenet_v3_small")).lower()
            tamano = int(config.get("img_size", 224))
            umbral = float(config.get("confidence_threshold", self.confidence_threshold))

            modelo = ConstructorModelo.crear(
                arquitectura, len(clases), preentrenado=False
            )
            estado = self._cargar_estado()
            faltantes, _ = modelo.load_state_dict(estado, strict=False)
            if faltantes:
                raise RuntimeError(f"Faltan llaves en el checkpoint: {faltantes[:5]}")

            modelo.to(self.device)
            modelo.eval()

            self.model = modelo
            self.classes = [str(c) for c in clases]
            self.arch = arquitectura
            self.img_size = tamano
            self.confidence_threshold = umbral
            self.ready = True
        except Exception as exc:
            self.error = str(exc)
            self.ready = False

    def _cargar_estado(self) -> dict:
        try:
            crudo = torch.load(
                self.weights_path, map_location=self.device, weights_only=True
            )
        except Exception:
            crudo = torch.load(
                self.weights_path, map_location=self.device, weights_only=False
            )

        if isinstance(crudo, dict):
            for llave in ("state_dict", "model_state_dict", "model"):
                if llave in crudo and isinstance(crudo[llave], dict):
                    crudo = crudo[llave]
                    break

        if not isinstance(crudo, dict):
            raise ValueError("El checkpoint no contiene un state_dict valido.")

        for prefijo in ("module.", "model.", "net."):
            crudo = ConstructorModelo.quitar_prefijo(crudo, prefijo)
        return crudo

    def predict_bytes(
        self,
        image_bytes: bytes,
        top_k: int = 3,
        use_tta: bool = False,
        include_heatmap: bool = False,
    ) -> dict:
        if not self.ready or self.model is None:
            raise FileNotFoundError(self.error or "Modelo de vision no disponible.")

        try:
            imagen = Image.open(BytesIO(image_bytes))
            imagen.verify()
            imagen = Image.open(BytesIO(image_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("El archivo no es una imagen valida.") from exc

        transformacion = GestorDatosVision.transformacion_base(self.img_size)
        if use_tta:
            vistas = [imagen, imagen.transpose(Image.FLIP_LEFT_RIGHT)]
            entrada = torch.stack([transformacion(v) for v in vistas]).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(entrada), dim=1).mean(dim=0)
        else:
            entrada = transformacion(imagen).unsqueeze(0).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(entrada), dim=1)[0]

        k = min(max(1, top_k), len(self.classes))
        mejores_probs, mejores_idx = torch.topk(probs, k=k)

        mejor_idx = int(mejores_idx[0].item())
        mejor_conf = round(float(mejores_probs[0].item()), 4)
        etiqueta = self.classes[mejor_idx]

        candidatos = [
            {
                "label": self.classes[int(i.item())],
                "confidence": round(float(p.item()), 4),
            }
            for p, i in zip(mejores_probs, mejores_idx)
        ]

        mapa = None
        if include_heatmap:
            rgb = np.asarray(imagen, dtype=np.uint8)
            b64 = GeneradorMapaCalor.generar_png_base64(
                rgb,
                self.model,
                mejor_idx,
                tamano_entrada=(self.img_size, self.img_size),
            )
            mapa = f"data:image/png;base64,{b64}"

        return {
            "label": etiqueta,
            "class_idx": mejor_idx,
            "confidence": mejor_conf,
            "low_confidence": mejor_conf < self.confidence_threshold,
            "candidates": candidatos,
            "heatmap": mapa,
        }
