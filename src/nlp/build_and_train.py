import re
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

CARPETA_RAIZ = Path(__file__).resolve().parents[2]
CARPETA_FICHAS = CARPETA_RAIZ / "base_conocimiento"
RUTA_CSV = CARPETA_RAIZ / "datos_entrenamiento/processed/nlp_train.csv"
CARPETA_SALIDA = CARPETA_RAIZ / "modelos/nlp"

EJEMPLOS_GENERALES = [
    "hola",
    "necesito ayuda con mi planta",
    "mi cultivo se ve mal",
    "tengo una plaga pero no se cual es",
    "que enfermedad tiene mi planta",
    "me puedes ayudar a diagnosticar",
    "las hojas se ven raras",
    "no se que le pasa a mi cultivo",
]


def leer_ficha_md(ruta: Path) -> tuple[str | None, list[str]]:
    texto = ruta.read_text(encoding="utf-8", errors="ignore")
    partes = re.split(r"^---\s*$", texto, maxsplit=2, flags=re.MULTILINE)
    if len(partes) < 3:
        return None, []

    encabezado, cuerpo = partes[1], partes[2]
    encontrado_id = re.search(r"^id:\s*(.+)$", encabezado, flags=re.MULTILINE)
    if not encontrado_id:
        return None, []

    etiqueta = encontrado_id.group(1).strip().strip('"').strip("'")
    ejemplos: list[str] = []

    encontrado_enf = re.search(r"^disease:\s*(.+)$", encabezado, flags=re.MULTILINE)
    if encontrado_enf:
        ejemplos.append(encontrado_enf.group(1).strip().strip('"').strip("'"))

    for pregunta in re.findall(
        r'^\s*-\s*"?([^"\n]+)"?\s*$', encabezado, flags=re.MULTILINE
    ):
        pregunta = pregunta.strip()
        if len(pregunta) > 10:
            ejemplos.append(pregunta)

    for seccion in ("Localización", "Síntomas y signos", "Condiciones predisponentes"):
        buscado = re.search(
            rf"\*\*{seccion}:\*\*\s*(.+?)(?=\n\s*-\s*\*\*|\Z)",
            cuerpo,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if buscado:
            contenido = re.sub(r"\s+", " ", buscado.group(1)).strip()
            if contenido:
                ejemplos.append(contenido)
                for trozo in re.split(r"[.;,]", contenido):
                    trozo = trozo.strip()
                    if len(trozo) >= 18:
                        ejemplos.append(trozo)

    return etiqueta, ejemplos


def main() -> None:
    filas: list[dict[str, str]] = []

    for cultivo in ("tomate", "chile"):
        carpeta = CARPETA_FICHAS / cultivo
        if not carpeta.exists():
            print(f"Aviso: no se encontro {carpeta}")
            continue
        for archivo_md in sorted(carpeta.rglob("*.md")):
            etiqueta, ejemplos = leer_ficha_md(archivo_md)
            if not etiqueta:
                continue

            if cultivo == "chile" and not etiqueta.startswith("chile_"):
                etiqueta = f"chile_{etiqueta}"

            for ejemplo in ejemplos:
                filas.append({"text": ejemplo, "label": etiqueta})

    for general in EJEMPLOS_GENERALES:
        filas.append({"text": general, "label": "consulta_general"})

    tabla = pd.DataFrame(filas).drop_duplicates().dropna(subset=["text", "label"])
    RUTA_CSV.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(RUTA_CSV, index=False, encoding="utf-8")
    print(
        f"CSV generado en: {RUTA_CSV} "
        f"({len(tabla)} ejemplos, {tabla['label'].nunique()} clases)"
    )

    modelo = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("clf", LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced")),
        ]
    )
    modelo.fit(tabla["text"], tabla["label"])

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    ruta_modelo = CARPETA_SALIDA / "nlp_intent_model.joblib"
    joblib.dump(modelo, ruta_modelo)
    print(f"Modelo guardado en: {ruta_modelo}")
    print("Clases entrenadas:", list(modelo.classes_))


if __name__ == "__main__":
    main()
