import base64
import io

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GeneradorMapaCalor:
    """Genera mapas de calor Grad-CAM para ver donde se enfoca el modelo."""

    MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    DESVIACION = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    @staticmethod
    def buscar_ultima_convolucion(modelo: nn.Module) -> nn.Module:
        ultima = None
        for modulo in modelo.modules():
            if isinstance(modulo, nn.Conv2d):
                ultima = modulo
        if ultima is None:
            raise ValueError("No se encontro ninguna capa convolucional en el modelo.")
        return ultima

    @staticmethod
    def aplicar_colores(mapa_normalizado: np.ndarray) -> np.ndarray:
        # Azul = baja activacion, verde/amarillo = media, rojo = alta
        x = np.clip(mapa_normalizado.astype(np.float32), 0.0, 1.0)
        rojo = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
        verde = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
        azul = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
        return np.clip(np.stack([rojo, verde, azul], axis=-1) * 255.0, 0, 255).astype(
            np.uint8
        )

    @classmethod
    def preparar_tensor(
        cls, imagen_rgb: np.ndarray, dispositivo: torch.device, tamano: tuple[int, int]
    ) -> torch.Tensor:
        foto = Image.fromarray(imagen_rgb, mode="RGB").resize(
            tamano, Image.Resampling.BILINEAR
        )
        arreglo = np.asarray(foto, dtype=np.float32) / 255.0
        arreglo = (arreglo - cls.MEDIA) / cls.DESVIACION
        return (
            torch.from_numpy(arreglo)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=dispositivo, dtype=torch.float32)
        )

    @classmethod
    def generar_superposicion(
        cls,
        imagen_rgb: np.ndarray,
        modelo: nn.Module,
        indice_clase: int,
        transparencia: float = 0.4,
        tamano_entrada: tuple[int, int] = (224, 224),
        capa_objetivo: nn.Module | None = None,
    ) -> np.ndarray:
        if (
            not isinstance(imagen_rgb, np.ndarray)
            or imagen_rgb.ndim != 3
            or imagen_rgb.shape[2] != 3
        ):
            raise ValueError("La imagen debe ser un arreglo numpy RGB (H, W, 3).")

        alto, ancho = imagen_rgb.shape[:2]
        base = np.clip(np.nan_to_num(imagen_rgb, nan=0.0), 0, 255).astype(np.uint8)
        dispositivo = (
            next(modelo.parameters()).device
            if any(True for _ in modelo.parameters())
            else torch.device("cpu")
        )
        capa = capa_objetivo or cls.buscar_ultima_convolucion(modelo)

        activaciones: list[torch.Tensor] = []
        gradientes: list[torch.Tensor] = []

        def guardar_activacion(_m, _entrada, salida):
            activaciones.append(salida)

        def guardar_gradiente(_m, _grad_ent, grad_sal):
            gradientes.append(grad_sal[0])

        h_adelante = capa.register_forward_hook(guardar_activacion)
        h_atras = capa.register_full_backward_hook(guardar_gradiente)

        estaba_entrenando = modelo.training
        modelo.eval()
        try:
            entrada = cls.preparar_tensor(base, dispositivo, tamano_entrada)
            modelo.zero_grad(set_to_none=True)
            salidas = modelo(entrada)
            if isinstance(salidas, (tuple, list)):
                salidas = salidas[0]
            indice = int(np.clip(indice_clase, 0, int(salidas.shape[-1]) - 1))
            salidas[:, indice].sum().backward()
        finally:
            h_adelante.remove()
            h_atras.remove()
            if estaba_entrenando:
                modelo.train()

        if not activaciones or not gradientes:
            raise RuntimeError("No se pudieron capturar gradientes para Grad-CAM.")

        act = activaciones[-1][0].detach().cpu().float()
        grad = gradientes[-1][0].detach().cpu().float()
        pesos = grad.mean(dim=(1, 2))

        mapa = F.relu((pesos[:, None, None] * act).sum(dim=0)).unsqueeze(0).unsqueeze(0)
        mapa = F.interpolate(
            mapa, size=(alto, ancho), mode="bilinear", align_corners=False
        )[0, 0].numpy()
        mapa = np.nan_to_num(mapa, nan=0.0, posinf=0.0, neginf=0.0)

        maximo = float(mapa.max())
        if maximo > 0.0:
            mapa = mapa / maximo

        colores = cls.aplicar_colores(mapa)
        alpha = float(np.clip(transparencia, 0.0, 1.0))
        mezcla = base.astype(np.float32) * (1.0 - alpha) + colores.astype(np.float32) * alpha
        return np.clip(np.nan_to_num(mezcla, nan=0.0, posinf=255.0), 0, 255).astype(
            np.uint8
        )

    @classmethod
    def generar_png_base64(
        cls,
        imagen_rgb: np.ndarray,
        modelo: nn.Module,
        indice_clase: int,
        transparencia: float = 0.4,
        tamano_entrada: tuple[int, int] = (224, 224),
        capa_objetivo: nn.Module | None = None,
    ) -> str:
        superposicion = cls.generar_superposicion(
            imagen_rgb,
            modelo,
            indice_clase,
            transparencia=transparencia,
            tamano_entrada=tamano_entrada,
            capa_objetivo=capa_objetivo,
        )
        memoria = io.BytesIO()
        Image.fromarray(superposicion, mode="RGB").save(memoria, format="PNG")
        return base64.b64encode(memoria.getvalue()).decode("ascii")
