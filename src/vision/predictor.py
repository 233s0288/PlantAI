import base64
import json
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

ROOT_DIR = Path(__file__).resolve().parents[2]
VISION_DIR = ROOT_DIR / "models/vision"
WEIGHTS_PATH = VISION_DIR / "vision_best.pth"
CONFIG_PATH = VISION_DIR / "vision_config.json"


def _strip_prefix(state_dict: dict, prefix: str) -> dict:
    if state_dict and all(k.startswith(prefix) for k in state_dict):
        return {k[len(prefix) :]: v for k, v in state_dict.items()}
    return state_dict


class VisionPredictor:
    def __init__(
        self,
        weights_path: Path = WEIGHTS_PATH,
        config_path: Path = CONFIG_PATH,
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
            self.error = "Faltan models/vision/vision_best.pth o models/vision/vision_config.json"
            return

        try:
            cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
            classes = cfg.get("classes", [])
            if not isinstance(classes, list) or len(classes) < 2:
                raise ValueError(
                    "vision_config.json debe incluir al menos 2 clases en 'classes'."
                )

            arch = str(cfg.get("arch", "mobilenet_v3_small")).lower()
            img_size = int(cfg.get("img_size", 224))
            threshold = float(
                cfg.get("confidence_threshold", self.confidence_threshold)
            )

            if arch == "resnet18":
                model = models.resnet18(weights=None)
                model.fc = nn.Linear(model.fc.in_features, len(classes))
            elif arch == "mobilenet_v3_small":
                model = models.mobilenet_v3_small(weights=None)
                in_features = model.classifier[-1].in_features
                model.classifier[-1] = nn.Linear(in_features, len(classes))
            elif arch == "efficientnet_b0":
                model = models.efficientnet_b0(weights=None)
                in_features = model.classifier[-1].in_features
                model.classifier[-1] = nn.Linear(in_features, len(classes))
            else:
                raise ValueError(f"Arquitectura no soportada: {arch}")

            try:
                raw_state = torch.load(
                    self.weights_path, map_location=self.device, weights_only=True
                )
            except Exception:
                raw_state = torch.load(
                    self.weights_path, map_location=self.device, weights_only=False
                )

            if isinstance(raw_state, dict):
                for key in ("state_dict", "model_state_dict", "model"):
                    if key in raw_state and isinstance(raw_state[key], dict):
                        raw_state = raw_state[key]
                        break

            if not isinstance(raw_state, dict):
                raise ValueError("El checkpoint no contiene un state_dict válido.")

            for prefix in ("module.", "model.", "net."):
                raw_state = _strip_prefix(raw_state, prefix)

            missing, _ = model.load_state_dict(raw_state, strict=False)
            if missing:
                raise RuntimeError(f"Faltan llaves en el checkpoint: {missing[:5]}")

            model.to(self.device)
            model.eval()

            self.model = model
            self.classes = [str(c) for c in classes]
            self.arch = arch
            self.img_size = img_size
            self.confidence_threshold = threshold
            self.ready = True
        except Exception as exc:
            self.error = str(exc)
            self.ready = False

    def _transform(self) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    def _capa_objetivo(self) -> nn.Module | None:
        # Elige la ultima capa convolucional segun el modelo
        if self.model is None:
            return None
        if self.arch == "resnet18" and hasattr(self.model, "layer4"):
            return self.model.layer4[-1]
        if (
            self.arch in ("mobilenet_v3_small", "efficientnet_b0")
            and hasattr(self.model, "features")
        ):
            return self.model.features[-1]
        return None

    def _color_mapa_calor(self, mapa: np.ndarray) -> np.ndarray:
        # Pasa valores de 0 a 1 a colores: azul (bajo), verde/amarillo (medio), rojo (alto)
        rojo = np.clip(1.5 - np.abs(4.0 * mapa - 3.0), 0.0, 1.0)
        verde = np.clip(1.5 - np.abs(4.0 * mapa - 2.0), 0.0, 1.0)
        azul = np.clip(1.5 - np.abs(4.0 * mapa - 1.0), 0.0, 1.0)
        return (np.stack([rojo, verde, azul], axis=-1) * 255).astype(np.uint8)

    def generar_mapa_calor(
        self, imagen: Image.Image, indice_clase: int
    ) -> str | None:
        # Genera el mapa de calor (Grad-CAM) encima de la foto original
        capa = self._capa_objetivo()
        if self.model is None or capa is None:
            return None

        activaciones: list[torch.Tensor] = []
        gradientes: list[torch.Tensor] = []

        def guardar_activacion(_modulo, _entrada, salida):
            activaciones.append(salida.detach())

        def guardar_gradiente(_modulo, _grad_entrada, grad_salida):
            gradientes.append(grad_salida[0].detach())

        hook_adelante = capa.register_forward_hook(guardar_activacion)
        hook_atras = capa.register_full_backward_hook(guardar_gradiente)

        try:
            entrada = self._transform()(imagen).unsqueeze(0).to(self.device)
            entrada.requires_grad_(True)
            self.model.zero_grad()
            salidas = self.model(entrada)
            puntaje = salidas[0, indice_clase]
            puntaje.backward()
        except Exception:
            return None
        finally:
            hook_adelante.remove()
            hook_atras.remove()

        if not activaciones or not gradientes:
            return None

        act = activaciones[0][0]
        grad = gradientes[0][0]
        pesos = grad.mean(dim=(1, 2), keepdim=True)
        mapa = (pesos * act).sum(dim=0)
        mapa = F.relu(mapa)

        minimo = mapa.min()
        maximo = mapa.max()
        if (maximo - minimo) > 1e-8:
            mapa = (mapa - minimo) / (maximo - minimo)
        else:
            mapa = torch.zeros_like(mapa)

        mapa_ajustado = (
            F.interpolate(
                mapa.unsqueeze(0).unsqueeze(0),
                size=(imagen.height, imagen.width),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            .cpu()
            .numpy()
        )
        colores = self._color_mapa_calor(mapa_ajustado)
        foto_base = np.array(imagen.convert("RGB"), dtype=np.float32)
        mezcla = np.clip(
            0.55 * foto_base + 0.45 * colores.astype(np.float32), 0, 255
        ).astype(np.uint8)

        imagen_final = Image.fromarray(mezcla)
        imagen_final.thumbnail((420, 420))
        memoria = BytesIO()
        imagen_final.save(memoria, format="PNG")
        texto_base64 = base64.b64encode(memoria.getvalue()).decode("ascii")
        return f"data:image/png;base64,{texto_base64}"

    def predict_bytes(
        self,
        image_bytes: bytes,
        top_k: int = 3,
        use_tta: bool = False,
        include_heatmap: bool = True,
    ) -> dict:
        if not self.ready or self.model is None:
            raise FileNotFoundError(self.error or "Modelo de visión no disponible.")

        try:
            image = Image.open(BytesIO(image_bytes))
            image.verify()
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(
                "El archivo no es una imagen válida o está corrupto."
            ) from exc

        tf = self._transform()
        if use_tta:
            # Test-Time Augmentation: promedia imagen original y volteada horizontalmente
            views = [image, image.transpose(Image.FLIP_LEFT_RIGHT)]
            tensor = torch.stack([tf(v) for v in views]).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1).mean(dim=0)
        else:
            tensor = tf(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[0]

        k = min(max(1, top_k), len(self.classes))
        top_probs, top_indices = torch.topk(probs, k=k)

        best_idx = int(top_indices[0].item())
        best_conf = round(float(top_probs[0].item()), 4)
        label = self.classes[best_idx]

        candidates = [
            {
                "label": self.classes[int(i.item())],
                "confidence": round(float(p.item()), 4),
            }
            for p, i in zip(top_probs, top_indices)
        ]

        heatmap = (
            self.generar_mapa_calor(image, best_idx)
            if include_heatmap
            else None
        )

        return {
            "label": label,
            "confidence": best_conf,
            "low_confidence": best_conf < self.confidence_threshold,
            "candidates": candidates,
            "heatmap": heatmap,
        }
