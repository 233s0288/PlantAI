import argparse
import copy
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchvision import datasets, models, transforms

# Rutas principales del proyecto
CARPETA_RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS_POR_DEFECTO = CARPETA_RAIZ / "datasets" / "raw"
CARPETA_SALIDA_POR_DEFECTO = CARPETA_RAIZ / "models" / "vision"
CARPETA_FICHAS_TOMATE = CARPETA_RAIZ / "knowledge_base" / "tomate"

# Valores de normalizacion estandar de ImageNet (deben coincidir con predictor.py)
MEDIA_IMAGENET = [0.485, 0.456, 0.406]
DESVIACION_IMAGENET = [0.229, 0.224, 0.225]


class SubconjuntoTransformado(Dataset):
    """Aplica transformaciones (aumento de datos o resize) a un subconjunto de imagenes."""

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


def crear_transformaciones(
    tamano_imagen: int,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Crea las transformaciones para entrenamiento y validacion."""
    transformacion_entrenamiento = transforms.Compose(
        [
            transforms.RandomResizedCrop(tamano_imagen, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEDIA_IMAGENET, std=DESVIACION_IMAGENET),
        ]
    )
    transformacion_validacion = transforms.Compose(
        [
            transforms.Resize((tamano_imagen, tamano_imagen)),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEDIA_IMAGENET, std=DESVIACION_IMAGENET),
        ]
    )
    return transformacion_entrenamiento, transformacion_validacion


def crear_modelo(
    arquitectura: str, cantidad_clases: int, congelar_base: bool
) -> nn.Module:
    """Construye el modelo preentrenado y ajusta la capa final a nuestras clases."""
    arquitectura = arquitectura.lower()

    if arquitectura == "mobilenet_v3_small":
        modelo = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT
        )
        if congelar_base:
            for parametro in modelo.features.parameters():
                parametro.requires_grad = False
        entradas_capa_final = modelo.classifier[-1].in_features
        modelo.classifier[-1] = nn.Linear(entradas_capa_final, cantidad_clases)
        return modelo

    if arquitectura == "resnet18":
        modelo = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        if congelar_base:
            for parametro in modelo.parameters():
                parametro.requires_grad = False
        modelo.fc = nn.Linear(modelo.fc.in_features, cantidad_clases)
        return modelo

    if arquitectura == "efficientnet_b0":
        modelo = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT
        )
        if congelar_base:
            for parametro in modelo.features.parameters():
                parametro.requires_grad = False
        entradas_capa_final = modelo.classifier[-1].in_features
        modelo.classifier[-1] = nn.Linear(entradas_capa_final, cantidad_clases)
        return modelo

    raise ValueError(
        f"Arquitectura no soportada: {arquitectura}. Usa 'mobilenet_v3_small', 'resnet18' o 'efficientnet_b0'."
    )


def cargar_conjuntos_de_datos(
    carpeta_datos: Path,
    tamano_imagen: int,
    proporcion_validacion: float,
    semilla: int,
) -> tuple[Dataset, Dataset, list[str]]:
    """Carga imagenes desde train/ y val/, o divide automaticamente una sola carpeta."""
    tf_entrenamiento, tf_validacion = crear_transformaciones(tamano_imagen)
    carpeta_train = carpeta_datos / "train"
    carpeta_val = carpeta_datos / "val"

    # Si las imagenes ya vienen separadas en carpetas train/ y val/, las usamos tal cual
    if carpeta_train.is_dir() and carpeta_val.is_dir():
        datos_entrenamiento = datasets.ImageFolder(
            carpeta_train, transform=tf_entrenamiento
        )
        datos_validacion = datasets.ImageFolder(carpeta_val, transform=tf_validacion)
        if datos_entrenamiento.classes != datos_validacion.classes:
            raise ValueError(
                f"Las clases de train ({datos_entrenamiento.classes}) y "
                f"val ({datos_validacion.classes}) no coinciden."
            )
        return datos_entrenamiento, datos_validacion, list(datos_entrenamiento.classes)

    # Si todas las imagenes estan juntas por enfermedad, separamos entrenamiento y validacion automaticamente
    datos_base = datasets.ImageFolder(carpeta_datos)
    if len(datos_base.classes) < 2:
        raise ValueError(
            f"Se necesitan al menos 2 carpetas de clase en {carpeta_datos}. "
            f"Encontradas: {datos_base.classes}"
        )

    indices_entrenamiento, indices_validacion = dividir_indices_estratificado(
        datos_base.targets, proporcion_validacion, semilla
    )

    datos_entrenamiento = SubconjuntoTransformado(
        Subset(datos_base, indices_entrenamiento), tf_entrenamiento
    )
    datos_validacion = SubconjuntoTransformado(
        Subset(datos_base, indices_validacion), tf_validacion
    )
    return datos_entrenamiento, datos_validacion, list(datos_base.classes)


def dividir_indices_estratificado(
    etiquetas: list[int], proporcion_validacion: float, semilla: int
) -> tuple[list[int], list[int]]:
    """Divide indices por clase para que ninguna enfermedad se quede solo en validacion."""
    generador = random.Random(semilla)
    por_clase: dict[int, list[int]] = {}
    for indice, etiqueta in enumerate(etiquetas):
        por_clase.setdefault(etiqueta, []).append(indice)

    indices_entrenamiento: list[int] = []
    indices_validacion: list[int] = []

    for indices_clase in por_clase.values():
        generador.shuffle(indices_clase)
        if len(indices_clase) <= 1:
            # Si solo hay 1 imagen, se deja en entrenamiento para que el modelo la vea
            indices_entrenamiento.extend(indices_clase)
            continue
        cantidad_val = max(1, int(round(len(indices_clase) * proporcion_validacion)))
        cantidad_val = min(cantidad_val, len(indices_clase) - 1)
        indices_validacion.extend(indices_clase[:cantidad_val])
        indices_entrenamiento.extend(indices_clase[cantidad_val:])

    if not indices_entrenamiento or not indices_validacion:
        raise ValueError(
            "No hay suficientes imagenes para dividir entre entrenamiento y validacion."
        )

    return indices_entrenamiento, indices_validacion


def obtener_etiquetas_dataset(conjunto: Dataset) -> list[int]:
    """Obtiene la lista de etiquetas numericas desde ImageFolder o SubconjuntoTransformado."""
    if isinstance(conjunto, SubconjuntoTransformado):
        sub = conjunto.subconjunto
        if isinstance(sub.dataset, datasets.ImageFolder):
            return [sub.dataset.targets[i] for i in sub.indices]
    if isinstance(conjunto, datasets.ImageFolder):
        return list(conjunto.targets)
    return []


def calcular_pesos_clases(
    etiquetas: list[int], cantidad_clases: int, dispositivo: torch.device
) -> torch.Tensor:
    """Calcula pesos suaves (1 / sqrt(conteo)) para equilibrar clases grandes y pequeñas."""
    conteos = [0] * cantidad_clases
    for etiqueta in etiquetas:
        if 0 <= etiqueta < cantidad_clases:
            conteos[etiqueta] += 1

    pesos_brutos = [1.0 / (max(1, c) ** 0.5) for c in conteos]
    promedio = sum(pesos_brutos) / max(1, len(pesos_brutos))
    pesos_normalizados = [p / promedio for p in pesos_brutos]
    return torch.tensor(pesos_normalizados, dtype=torch.float32, device=dispositivo)


def avisar_clases_sin_ficha(clases: list[str]) -> None:
    """Muestra un aviso si alguna carpeta no tiene ficha en knowledge_base/tomate/."""
    if not CARPETA_FICHAS_TOMATE.is_dir():
        return
    fichas_conocidas = {ruta.stem.lower() for ruta in CARPETA_FICHAS_TOMATE.glob("*.md")}
    clases_desconocidas = [c for c in clases if c.lower() not in fichas_conocidas]
    if clases_desconocidas:
        print(
            "[Aviso] Estas clases no tienen ficha con el mismo id en "
            f"knowledge_base/tomate/: {clases_desconocidas}"
        )


def ejecutar_epoca(
    modelo: nn.Module,
    cargador: DataLoader,
    funcion_perdida: nn.Module,
    dispositivo: torch.device,
    optimizador: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Ejecuta una vuelta completa (epoca) de entrenamiento o validacion."""
    esta_entrenando = optimizador is not None
    modelo.train() if esta_entrenando else modelo.eval()

    perdida_total = 0.0
    aciertos = 0
    total_imagenes = 0

    contexto = torch.enable_grad() if esta_entrenando else torch.no_grad()
    with contexto:
        for lote_imagenes, lote_etiquetas in cargador:
            lote_imagenes = lote_imagenes.to(dispositivo)
            lote_etiquetas = lote_etiquetas.to(dispositivo)

            if esta_entrenando:
                optimizador.zero_grad()

            salidas = modelo(lote_imagenes)
            perdida = funcion_perdida(salidas, lote_etiquetas)

            if esta_entrenando:
                perdida.backward()
                optimizador.step()

            perdida_total += perdida.item() * lote_imagenes.size(0)
            predicciones = salidas.argmax(dim=1)
            aciertos += (predicciones == lote_etiquetas).sum().item()
            total_imagenes += lote_etiquetas.size(0)

    perdida_promedio = perdida_total / max(1, total_imagenes)
    precision = aciertos / max(1, total_imagenes)
    return perdida_promedio, precision


def leer_argumentos() -> argparse.Namespace:
    """Define las opciones que se pueden pasar por linea de comandos."""
    lector = argparse.ArgumentParser(
        description="Entrena un clasificador de imagenes compatible con VisionPredictor."
    )
    lector.add_argument(
        "--data-dir",
        type=Path,
        default=CARPETA_DATOS_POR_DEFECTO,
        help="Carpeta con subcarpetas por clase (o con train/ y val/).",
    )
    lector.add_argument(
        "--out-dir",
        type=Path,
        default=CARPETA_SALIDA_POR_DEFECTO,
        help="Carpeta donde se guardaran vision_best.pth y vision_config.json.",
    )
    lector.add_argument(
        "--arch",
        choices=["mobilenet_v3_small", "resnet18", "efficientnet_b0"],
        default="mobilenet_v3_small",
    )
    lector.add_argument("--img-size", type=int, default=224)
    lector.add_argument("--epochs", type=int, default=10)
    lector.add_argument("--batch-size", type=int, default=16)
    lector.add_argument("--lr", type=float, default=1e-3)
    lector.add_argument("--val-split", type=float, default=0.2)
    lector.add_argument("--confidence-threshold", type=float, default=0.70)
    lector.add_argument("--freeze-backbone", action="store_true")
    lector.add_argument(
        "--sin-pesos-clases",
        action="store_true",
        help="Desactiva el balanceo automatico por clase en la funcion de perdida.",
    )
    lector.add_argument(
        "--sin-muestreo-balanceado",
        action="store_true",
        help="Desactiva WeightedRandomSampler durante el entrenamiento.",
    )
    lector.add_argument("--seed", type=int, default=42)
    return lector.parse_args()


def main() -> None:
    argumentos = leer_argumentos()
    torch.manual_seed(argumentos.seed)
    random.seed(argumentos.seed)

    if not argumentos.data_dir.is_dir():
        raise FileNotFoundError(
            f"No existe la carpeta de imagenes: {argumentos.data_dir}\n"
            "Crea subcarpetas por clase dentro de datasets/raw/ (ej: datasets/raw/tizon_temprano/)."
        )

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {dispositivo}")

    datos_entrenamiento, datos_validacion, clases = cargar_conjuntos_de_datos(
        argumentos.data_dir,
        argumentos.img_size,
        argumentos.val_split,
        argumentos.seed,
    )
    avisar_clases_sin_ficha(clases)
    print(
        f"Clases ({len(clases)}): {clases}\n"
        f"Imagenes entrenamiento: {len(datos_entrenamiento)} | validacion: {len(datos_validacion)}"
    )

    etiquetas_train = obtener_etiquetas_dataset(datos_entrenamiento)
    if not argumentos.sin_muestreo_balanceado and etiquetas_train:
        conteos_train = [0] * len(clases)
        for etiqueta in etiquetas_train:
            if 0 <= etiqueta < len(clases):
                conteos_train[etiqueta] += 1
        # Peso suave por imagen (1 / sqrt(n)) para que salgan mas las clases chicas
        pesos_muestra = [
            1.0 / (max(1, conteos_train[et]) ** 0.5) for et in etiquetas_train
        ]
        muestreador = WeightedRandomSampler(
            weights=pesos_muestra,
            num_samples=len(pesos_muestra),
            replacement=True,
        )
        cargador_entrenamiento = DataLoader(
            datos_entrenamiento,
            batch_size=argumentos.batch_size,
            sampler=muestreador,
        )
        print("Muestreo balanceado: activado (WeightedRandomSampler)")
    else:
        cargador_entrenamiento = DataLoader(
            datos_entrenamiento, batch_size=argumentos.batch_size, shuffle=True
        )
        print("Muestreo balanceado: desactivado")

    cargador_validacion = DataLoader(
        datos_validacion, batch_size=argumentos.batch_size, shuffle=False
    )

    modelo = crear_modelo(
        argumentos.arch, len(clases), argumentos.freeze_backbone
    ).to(dispositivo)

    if argumentos.sin_pesos_clases:
        funcion_perdida = nn.CrossEntropyLoss(label_smoothing=0.05)
        print("Pesos por clase: desactivados")
    else:
        pesos_clases = calcular_pesos_clases(
            etiquetas_train, len(clases), dispositivo
        )
        funcion_perdida = nn.CrossEntropyLoss(
            weight=pesos_clases, label_smoothing=0.05
        )
        print("Pesos por clase: activados (balanceo automatico)")

    parametros_entrenables = [p for p in modelo.parameters() if p.requires_grad]
    optimizador = torch.optim.AdamW(
        parametros_entrenables, lr=argumentos.lr, weight_decay=1e-4
    )
    ajustador_lr = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizador, T_max=argumentos.epochs
    )

    mejor_precision_val = -1.0
    mejor_perdida_val = float("inf")
    mejores_pesos = copy.deepcopy(modelo.state_dict())

    for epoca in range(1, argumentos.epochs + 1):
        perdida_train, precision_train = ejecutar_epoca(
            modelo, cargador_entrenamiento, funcion_perdida, dispositivo, optimizador
        )
        perdida_val, precision_val = ejecutar_epoca(
            modelo, cargador_validacion, funcion_perdida, dispositivo
        )
        ajustador_lr.step()

        print(
            f"Epoca {epoca:02d}/{argumentos.epochs:02d} | "
            f"perdida_train={perdida_train:.4f} precision_train={precision_train:.3f} | "
            f"perdida_val={perdida_val:.4f} precision_val={precision_val:.3f}"
        )

        # Guardamos siempre los pesos de la mejor epoca en validacion
        if precision_val > mejor_precision_val or (
            precision_val == mejor_precision_val and perdida_val < mejor_perdida_val
        ):
            mejor_precision_val = precision_val
            mejor_perdida_val = perdida_val
            mejores_pesos = copy.deepcopy(modelo.state_dict())

    argumentos.out_dir.mkdir(parents=True, exist_ok=True)
    ruta_pesos = argumentos.out_dir / "vision_best.pth"
    ruta_config = argumentos.out_dir / "vision_config.json"

    torch.save(mejores_pesos, ruta_pesos)
    # Las llaves de este JSON deben quedar en ingles porque asi las lee predictor.py
    configuracion = {
        "arch": argumentos.arch,
        "img_size": argumentos.img_size,
        "confidence_threshold": argumentos.confidence_threshold,
        "classes": clases,
    }
    ruta_config.write_text(
        json.dumps(configuracion, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"\nModelo guardado en: {ruta_pesos}\n"
        f"Configuracion guardada en: {ruta_config}\n"
        f"Mejor precision en validacion: {mejor_precision_val:.3f} (perdida={mejor_perdida_val:.4f})"
    )


if __name__ == "__main__":
    main()
