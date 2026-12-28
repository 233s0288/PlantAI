import argparse
from pathlib import Path

from src.vision.datos import GestorDatosVision
from src.vision.entrenador import EntrenadorVision
from src.vision.modelos import ARQUITECTURAS_VALIDAS

CARPETA_RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS_DEFECTO = CARPETA_RAIZ / "datos_entrenamiento" / "raw"
CARPETA_SALIDA_DEFECTO = CARPETA_RAIZ / "modelos" / "vision"

# Se mantiene este alias por compatibilidad con scripts anteriores
dividir_indices_estratificado = GestorDatosVision.dividir_por_clase


def leer_argumentos() -> argparse.Namespace:
    lector = argparse.ArgumentParser(
        description="Entrena un modelo de vision para PlantAI."
    )
    lector.add_argument("--data-dir", type=Path, default=CARPETA_DATOS_DEFECTO)
    lector.add_argument("--out-dir", type=Path, default=CARPETA_SALIDA_DEFECTO)
    lector.add_argument(
        "--arch", choices=list(ARQUITECTURAS_VALIDAS), default="efficientnet_b0"
    )
    lector.add_argument("--img-size", type=int, default=224)
    lector.add_argument("--epochs", type=int, default=20)
    lector.add_argument("--batch-size", type=int, default=16)
    lector.add_argument("--lr", type=float, default=3e-4)
    lector.add_argument("--val-split", type=float, default=0.2)
    lector.add_argument("--confidence-threshold", type=float, default=0.70)
    lector.add_argument("--freeze-backbone", action="store_true")
    lector.add_argument("--sin-pesos-clases", action="store_true")
    lector.add_argument("--sin-muestreo-balanceado", action="store_true")
    lector.add_argument("--seed", type=int, default=42)
    return lector.parse_args()


def main() -> None:
    args = leer_argumentos()
    entrenador = EntrenadorVision(
        carpeta_datos=args.data_dir,
        carpeta_salida=args.out_dir,
        arquitectura=args.arch,
        tamano_imagen=args.img_size,
        epocas=args.epochs,
        tamano_lote=args.batch_size,
        tasa_aprendizaje=args.lr,
        proporcion_val=args.val_split,
        umbral_confianza=args.confidence_threshold,
        congelar_base=args.freeze_backbone,
        usar_pesos_clases=not args.sin_pesos_clases,
        usar_muestreo_balanceado=not args.sin_muestreo_balanceado,
        semilla=args.seed,
    )
    entrenador.entrenar()


if __name__ == "__main__":
    main()
