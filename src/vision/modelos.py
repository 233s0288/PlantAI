import torch.nn as nn
from torchvision import models

# Arquitecturas que soporta el proyecto
ARQUITECTURAS_VALIDAS = ("mobilenet_v3_small", "resnet18", "efficientnet_b0")


class ConstructorModelo:
    """Crea modelos de vision listos para entrenar o hacer predicciones."""

    @staticmethod
    def crear(
        arquitectura: str,
        cantidad_clases: int,
        preentrenado: bool = True,
        congelar_base: bool = False,
    ) -> nn.Module:
        nombre = arquitectura.lower().strip()

        if nombre == "mobilenet_v3_small":
            pesos = (
                models.MobileNet_V3_Small_Weights.DEFAULT if preentrenado else None
            )
            modelo = models.mobilenet_v3_small(weights=pesos)
            if congelar_base:
                for p in modelo.features.parameters():
                    p.requires_grad = False
            entradas = modelo.classifier[-1].in_features
            modelo.classifier[-1] = nn.Linear(entradas, cantidad_clases)
            return modelo

        if nombre == "resnet18":
            pesos = models.ResNet18_Weights.DEFAULT if preentrenado else None
            modelo = models.resnet18(weights=pesos)
            if congelar_base:
                for p in modelo.parameters():
                    p.requires_grad = False
            entradas = modelo.fc.in_features
            modelo.fc = nn.Linear(entradas, cantidad_clases)
            return modelo

        if nombre == "efficientnet_b0":
            pesos = models.EfficientNet_B0_Weights.DEFAULT if preentrenado else None
            modelo = models.efficientnet_b0(weights=pesos)
            if congelar_base:
                for p in modelo.features.parameters():
                    p.requires_grad = False
            entradas = modelo.classifier[-1].in_features
            modelo.classifier[-1] = nn.Linear(entradas, cantidad_clases)
            return modelo

        raise ValueError(
            f"Arquitectura no soportada: {arquitectura}. "
            f"Usa una de: {', '.join(ARQUITECTURAS_VALIDAS)}."
        )

    @staticmethod
    def quitar_prefijo(pesos: dict, prefijo: str) -> dict:
        if pesos and all(k.startswith(prefijo) for k in pesos):
            return {k[len(prefijo) :]: v for k, v in pesos.items()}
        return pesos
