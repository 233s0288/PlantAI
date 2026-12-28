import copy
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.vision.datos import GestorDatosVision
from src.vision.modelos import ConstructorModelo


class EntrenadorVision:
    """Controla el ciclo completo de entrenamiento y guardado del modelo."""

    def __init__(
        self,
        carpeta_datos: Path,
        carpeta_salida: Path,
        arquitectura: str = "efficientnet_b0",
        tamano_imagen: int = 224,
        epocas: int = 20,
        tamano_lote: int = 16,
        tasa_aprendizaje: float = 3e-4,
        proporcion_val: float = 0.2,
        umbral_confianza: float = 0.70,
        congelar_base: bool = False,
        usar_pesos_clases: bool = True,
        usar_muestreo_balanceado: bool = True,
        semilla: int = 42,
    ) -> None:
        self.carpeta_datos = Path(carpeta_datos)
        self.carpeta_salida = Path(carpeta_salida)
        self.arquitectura = arquitectura
        self.tamano_imagen = tamano_imagen
        self.epocas = epocas
        self.tamano_lote = tamano_lote
        self.tasa_aprendizaje = tasa_aprendizaje
        self.proporcion_val = proporcion_val
        self.umbral_confianza = umbral_confianza
        self.congelar_base = congelar_base
        self.usar_pesos_clases = usar_pesos_clases
        self.usar_muestreo_balanceado = usar_muestreo_balanceado
        self.semilla = semilla
        self.dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _correr_epoca(
        self,
        modelo: nn.Module,
        cargador: DataLoader,
        perdida_fn: nn.Module,
        optimizador: torch.optim.Optimizer | None = None,
    ) -> tuple[float, float]:
        entrenando = optimizador is not None
        modelo.train() if entrenando else modelo.eval()

        perdida_total = 0.0
        aciertos = 0
        total = 0

        contexto = torch.enable_grad() if entrenando else torch.no_grad()
        with contexto:
            for imagenes, etiquetas in cargador:
                imagenes = imagenes.to(self.dispositivo)
                etiquetas = etiquetas.to(self.dispositivo)

                if entrenando:
                    optimizador.zero_grad()

                salidas = modelo(imagenes)
                perdida = perdida_fn(salidas, etiquetas)

                if entrenando:
                    perdida.backward()
                    optimizador.step()

                perdida_total += perdida.item() * imagenes.size(0)
                aciertos += (salidas.argmax(dim=1) == etiquetas).sum().item()
                total += etiquetas.size(0)

        return perdida_total / max(1, total), aciertos / max(1, total)

    def entrenar(self) -> tuple[float, float]:
        torch.manual_seed(self.semilla)
        random.seed(self.semilla)

        if not self.carpeta_datos.is_dir():
            raise FileNotFoundError(
                f"No existe la carpeta de imagenes: {self.carpeta_datos}"
            )

        ds_train, ds_val, clases = GestorDatosVision.cargar(
            self.carpeta_datos,
            self.tamano_imagen,
            self.proporcion_val,
            self.semilla,
        )
        print(f"Dispositivo: {self.dispositivo}")
        print(f"Clases ({len(clases)}) | train: {len(ds_train)} | val: {len(ds_val)}")

        etiquetas_train = GestorDatosVision.obtener_etiquetas(ds_train)
        if self.usar_muestreo_balanceado and etiquetas_train:
            muestreador = GestorDatosVision.crear_muestreador(
                etiquetas_train, len(clases)
            )
            cargador_train = DataLoader(
                ds_train, batch_size=self.tamano_lote, sampler=muestreador
            )
        else:
            cargador_train = DataLoader(
                ds_train, batch_size=self.tamano_lote, shuffle=True
            )

        cargador_val = DataLoader(
            ds_val, batch_size=self.tamano_lote, shuffle=False
        )

        modelo = ConstructorModelo.crear(
            self.arquitectura,
            len(clases),
            preentrenado=True,
            congelar_base=self.congelar_base,
        ).to(self.dispositivo)

        if self.usar_pesos_clases and etiquetas_train:
            pesos = GestorDatosVision.calcular_pesos_clases(
                etiquetas_train, len(clases), self.dispositivo
            )
            perdida_fn = nn.CrossEntropyLoss(weight=pesos, label_smoothing=0.05)
        else:
            perdida_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

        parametros = [p for p in modelo.parameters() if p.requires_grad]
        optimizador = torch.optim.AdamW(
            parametros, lr=self.tasa_aprendizaje, weight_decay=1e-4
        )
        ajustador = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizador, T_max=self.epocas
        )

        mejor_acc = -1.0
        mejor_perdida = float("inf")
        mejores_pesos = copy.deepcopy(modelo.state_dict())

        for epoca in range(1, self.epocas + 1):
            p_train, acc_train = self._correr_epoca(
                modelo, cargador_train, perdida_fn, optimizador
            )
            p_val, acc_val = self._correr_epoca(modelo, cargador_val, perdida_fn)
            ajustador.step()

            print(
                f"Epoca {epoca:02d}/{self.epocas:02d} | "
                f"train: {acc_train:.3f} (loss {p_train:.4f}) | "
                f"val: {acc_val:.3f} (loss {p_val:.4f})"
            )

            if acc_val > mejor_acc or (
                acc_val == mejor_acc and p_val < mejor_perdida
            ):
                mejor_acc = acc_val
                mejor_perdida = p_val
                mejores_pesos = copy.deepcopy(modelo.state_dict())

        self._guardar_modelo(mejores_pesos, clases)
        print(f"Mejor validacion: {mejor_acc:.3f} (loss {mejor_perdida:.4f})")
        return mejor_acc, mejor_perdida

    def _guardar_modelo(self, pesos: dict, clases: list[str]) -> None:
        self.carpeta_salida.mkdir(parents=True, exist_ok=True)
        ruta_pesos = self.carpeta_salida / "vision_best.pth"
        ruta_config = self.carpeta_salida / "vision_config.json"

        torch.save(pesos, ruta_pesos)
        config = {
            "arch": self.arquitectura,
            "img_size": self.tamano_imagen,
            "confidence_threshold": self.umbral_confianza,
            "classes": clases,
        }
        ruta_config.write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Guardado en: {ruta_pesos} y {ruta_config}")
