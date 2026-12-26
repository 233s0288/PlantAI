from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


def _find_last_conv_module(model: nn.Module) -> nn.Module:
    """Localiza la última capa convolucional 2D (soporta Sequential y wrappers)."""
    last_conv: nn.Module | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("No se encontró ninguna capa nn.Conv2d en el modelo.")
    return last_conv


def _jet_colormap_rgb(cam_01: np.ndarray) -> np.ndarray:
    """Aplica un mapa de calor estilo JET sobre un arreglo 2D en [0, 1] -> RGB uint8."""
    x = np.clip(cam_01.astype(np.float32), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _prepare_tensor(
    rgb_image: np.ndarray,
    device: torch.device,
    size: tuple[int, int] = (224, 224),
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    pil_img = Image.fromarray(rgb_image, mode="RGB").resize(
        size, Image.Resampling.BILINEAR
    )
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    mean_arr = np.array(mean, dtype=np.float32)
    std_arr = np.array(std, dtype=np.float32)
    arr = (arr - mean_arr) / std_arr
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device=device, dtype=torch.float32)


def compute_gradcam_overlay(
    rgb_image: np.ndarray,
    model: nn.Module,
    class_idx: int,
    *,
    alpha: float = 0.4,
    input_size: tuple[int, int] = (224, 224),
    target_layer: nn.Module | None = None,
) -> np.ndarray:
    """Función pura: devuelve la superposición Grad-CAM como arreglo RGB (H, W, 3)."""
    if (
        not isinstance(rgb_image, np.ndarray)
        or rgb_image.ndim != 3
        or rgb_image.shape[2] != 3
    ):
        raise ValueError("rgb_image debe ser un arreglo numpy con forma (H, W, 3).")

    orig_h, orig_w = rgb_image.shape[:2]
    base_rgb = np.clip(np.nan_to_num(rgb_image, nan=0.0), 0, 255).astype(np.uint8)

    device = (
        next(model.parameters()).device
        if any(True for _ in model.parameters())
        else torch.device("cpu")
    )
    layer = target_layer or _find_last_conv_module(model)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out)

    def bwd_hook(
        _module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]
    ) -> None:
        gradients.append(grad_out[0])

    h_fwd = layer.register_forward_hook(fwd_hook)
    h_bwd = layer.register_full_backward_hook(bwd_hook)

    was_training = model.training
    model.eval()
    try:
        x = _prepare_tensor(base_rgb, device=device, size=input_size)
        model.zero_grad(set_to_none=True)
        logits = model(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        num_classes = int(logits.shape[-1])
        idx = int(np.clip(class_idx, 0, num_classes - 1))
        score = logits[:, idx].sum()
        score.backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()
        if was_training:
            model.train()

    if not activations or not gradients:
        raise RuntimeError("No se capturaron activaciones o gradientes para Grad-CAM.")

    acts = activations[-1][0].detach().cpu().float()  # (C, H, W)
    grads = gradients[-1][0].detach().cpu().float()  # (C, H, W)
    weights = grads.mean(dim=(1, 2))  # (C,)

    cam = F.relu((weights[:, None, None] * acts).sum(dim=0)).unsqueeze(0).unsqueeze(0)
    cam_resized = F.interpolate(
        cam, size=(orig_h, orig_w), mode="bilinear", align_corners=False
    )[0, 0].numpy()

    cam_resized = np.nan_to_num(cam_resized, nan=0.0, posinf=0.0, neginf=0.0)
    max_val = float(cam_resized.max())
    if max_val > 0.0:
        cam_resized = cam_resized / max_val

    heatmap_rgb = _jet_colormap_rgb(cam_resized)
    blend_alpha = float(np.clip(alpha, 0.0, 1.0))
    overlay = (
        base_rgb.astype(np.float32) * (1.0 - blend_alpha)
        + heatmap_rgb.astype(np.float32) * blend_alpha
    )
    overlay = np.nan_to_num(overlay, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def gradcam_overlay_png_base64(
    rgb_image: np.ndarray,
    model: nn.Module,
    class_idx: int,
    *,
    alpha: float = 0.4,
    input_size: tuple[int, int] = (224, 224),
    target_layer: nn.Module | None = None,
) -> str:
    """Devuelve la superposición Grad-CAM en PNG base64."""
    overlay_rgb = compute_gradcam_overlay(
        rgb_image,
        model,
        class_idx,
        alpha=alpha,
        input_size=input_size,
        target_layer=target_layer,
    )
    buf = io.BytesIO()
    Image.fromarray(overlay_rgb, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
