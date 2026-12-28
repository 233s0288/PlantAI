import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

# Valores estandar de normalizacion ImageNet
MEDIA_IMAGENET = [0.485, 0.456, 0.406]
DESVIACION_IMAGENET = [0.229, 0.224, 0.225]


class SubconjuntoConTransformacion(Dataset):
    """Aplica transformaciones solo a una parte de las imagenes."""

    def __init__(self, subconjunto: Subset, transformacion: transforms.Compose) -> None:
        self.subconjunto = subconjunto
        self.transformacion = transformacion

    def __len__(self) -> int:
        return len(self.subconjunto)

    def __getitem__(self, indice: int):
        imagen, etiqueta = self.subconjunto[indice]
        if self.transformacion:
            imagen = self.transformacion(imagen)
        return imagen, etiqueta


class GestorDatosVision:
    """Se encarga de preparar imagenes, dividir datos y balancear clases."""

    @staticmethod
    def transformacion_base(tamano_imagen: int) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.Resize((tamano_imagen, tamano_imagen)),
                transforms.ToTensor(),
                transforms.Normalize(mean=MEDIA_IMAGENET, std=DESVIACION_IMAGENET),
            ]
        )

    @staticmethod
    def transformacion_entrenamiento(tamano_imagen: int) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(tamano_imagen, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(20),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=MEDIA_IMAGENET, std=DESVIACION_IMAGENET),
            ]
        )

    @staticmethod
    def dividir_por_clase(
        etiquetas: list[int], proporcion_val: float, semilla: int
    ) -> tuple[list[int], list[int]]:
        # Separa entrenamiento y validacion manteniendo ejemplos de cada clase
        generador = random.Random(semilla)
        por_clase: dict[int, list[int]] = {}
        for i, etiqueta in enumerate(etiquetas):
            por_clase.setdefault(etiqueta, []).append(i)

        indices_train: list[int] = []
        indices_val: list[int] = []

        for lista in por_clase.values():
            generador.shuffle(lista)
            if len(lista) <= 1:
                indices_train.extend(lista)
                continue
            cuantas_val = max(1, int(round(len(lista) * proporcion_val)))
            cuantas_val = min(cuantas_val, len(lista) - 1)
            indices_val.extend(lista[:cuantas_val])
            indices_train.extend(lista[cuantas_val:])

        if not indices_train or not indices_val:
            raise ValueError("No hay suficientes imagenes para dividir train y val.")

        return indices_train, indices_val

    @classmethod
    def cargar(
        cls,
        carpeta_datos: Path,
        tamano_imagen: int,
        proporcion_val: float,
        semilla: int,
    ) -> tuple[Dataset, Dataset, list[str]]:
        tf_train = cls.transformacion_entrenamiento(tamano_imagen)
        tf_val = cls.transformacion_base(tamano_imagen)
        carpeta_train = carpeta_datos / "train"
        carpeta_val = carpeta_datos / "val"

        # Si ya vienen separadas en carpetas train/ y val/
        if carpeta_train.is_dir() and carpeta_val.is_dir():
            ds_train = datasets.ImageFolder(carpeta_train, transform=tf_train)
            ds_val = datasets.ImageFolder(carpeta_val, transform=tf_val)
            if ds_train.classes != ds_val.classes:
                raise ValueError("Las clases de train/ y val/ no coinciden.")
            return ds_train, ds_val, list(ds_train.classes)

        # Si estan todas juntas por enfermedad, dividimos automaticamente
        base = datasets.ImageFolder(carpeta_datos)
        if len(base.classes) < 2:
            raise ValueError(
                f"Se necesitan al menos 2 carpetas de clase en {carpeta_datos}."
            )

        idx_train, idx_val = cls.dividir_por_clase(
            base.targets, proporcion_val, semilla
        )
        ds_train = SubconjuntoConTransformacion(Subset(base, idx_train), tf_train)
        ds_val = SubconjuntoConTransformacion(Subset(base, idx_val), tf_val)
        return ds_train, ds_val, list(base.classes)

    @staticmethod
    def obtener_etiquetas(conjunto: Dataset) -> list[int]:
        if isinstance(conjunto, SubconjuntoConTransformacion):
            sub = conjunto.subconjunto
            if isinstance(sub.dataset, datasets.ImageFolder):
                return [sub.dataset.targets[i] for i in sub.indices]
        if isinstance(conjunto, datasets.ImageFolder):
            return list(conjunto.targets)
        return []

    @staticmethod
    def calcular_pesos_clases(
        etiquetas: list[int], total_clases: int, dispositivo: torch.device
    ) -> torch.Tensor:
        conteos = [0] * total_clases
        for et in etiquetas:
            if 0 <= et < total_clases:
                conteos[et] += 1
        brutos = [1.0 / (max(1, c) ** 0.5) for c in conteos]
        promedio = sum(brutos) / max(1, len(brutos))
        return torch.tensor(
            [p / promedio for p in brutos], dtype=torch.float32, device=dispositivo
        )

    @staticmethod
    def crear_muestreador(
        etiquetas: list[int], total_clases: int
    ) -> WeightedRandomSampler:
        conteos = [0] * total_clases
        for et in etiquetas:
            if 0 <= et < total_clases:
                conteos[et] += 1
        pesos = [1.0 / (max(1, conteos[et]) ** 0.5) for et in etiquetas]
        return WeightedRandomSampler(
            weights=pesos, num_samples=len(pesos), replacement=True
        )
