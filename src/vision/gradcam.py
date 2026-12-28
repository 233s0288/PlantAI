import numpy as np
import torch.nn as nn

from src.vision.mapa_calor import GeneradorMapaCalor


def compute_gradcam_overlay(
    rgb_image: np.ndarray,
    model: nn.Module,
    class_idx: int,
    *,
    alpha: float = 0.4,
    input_size: tuple[int, int] = (224, 224),
    target_layer: nn.Module | None = None,
) -> np.ndarray:
    """Wrapper compatible con main.py que usa GeneradorMapaCalor."""
    return GeneradorMapaCalor.generar_superposicion(
        imagen_rgb=rgb_image,
        modelo=model,
        indice_clase=class_idx,
        transparencia=alpha,
        tamano_entrada=input_size,
        capa_objetivo=target_layer,
    )


def gradcam_overlay_png_base64(
    rgb_image: np.ndarray,
    model: nn.Module,
    class_idx: int,
    *,
    alpha: float = 0.4,
    input_size: tuple[int, int] = (224, 224),
    target_layer: nn.Module | None = None,
) -> str:
    """Wrapper compatible con main.py que devuelve PNG en base64."""
    return GeneradorMapaCalor.generar_png_base64(
        imagen_rgb=rgb_image,
        modelo=model,
        indice_clase=class_idx,
        transparencia=alpha,
        tamano_entrada=input_size,
        capa_objetivo=target_layer,
    )
