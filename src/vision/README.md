# Módulo de Visión Artificial

## 1. Estructura del dataset

Coloca tus imágenes agrupadas por clase dentro de `datos_entrenamiento/raw/`:

```text
datos_entrenamiento/raw/
  tizon_temprano/
    img001.jpg
    img002.jpg
  tizon_tardio/
    img001.jpg
  mancha_bacteriana/
    img001.jpg
```

También se admite una división manual `datos_entrenamiento/raw/train/<clase>/` y `datos_entrenamiento/raw/val/<clase>/`.

> **Importante:** los nombres de las carpetas deben coincidir con los `id` de las fichas en `base_conocimiento/tomate/` para que `/diagnose` devuelva automáticamente la recomendación correspondiente (por ejemplo: `tizon_temprano`, `tizon_tardio`, `mancha_bacteriana`, `mancha_gris`, `marchitez_por_fusarium`, `marchitez_por_verticillium`, `moho_de_la_hoja`, `moho_gris`, `polvillo_o_cenicilla`, `peste_negra`, `begomovirus`, etc.).

## 2. Entrenamiento

```bash
python -m src.vision.train_vision \
  --data-dir datos_entrenamiento/raw \
  --arch mobilenet_v3_small \
  --epochs 10 \
  --batch-size 16
```

Opciones útiles:
- `--arch`: `mobilenet_v3_small` (ligero, por defecto) o `resnet18`.
- `--freeze-backbone`: entrena solo la capa final (recomendado cuando hay pocas imágenes).
- `--val-split`: proporción para validación si no usas carpetas `train/` y `val/` (por defecto `0.2`).
- `--confidence-threshold`: umbral de confianza que se guarda en `vision_config.json` (por defecto `0.70`).

## 3. Salida generada

El script genera automáticamente los dos archivos que necesita `src/vision/predictor.py`:
- `modelos/vision/vision_best.pth`
- `modelos/vision/vision_config.json`

## 4. Probar en la API

```bash
uvicorn src.api.main:app --reload
```

Luego verifica `GET /health` (`"vision_ready": true`) o envía una imagen a `POST /diagnose`.
