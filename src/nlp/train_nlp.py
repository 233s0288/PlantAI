from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

CARPETA_RAIZ = Path(__file__).resolve().parents[2]
RUTA_DATOS = CARPETA_RAIZ / "datos_entrenamiento/processed/nlp_train.csv"
CARPETA_SALIDA = CARPETA_RAIZ / "modelos/nlp"


def main() -> None:
    tabla = pd.read_csv(RUTA_DATOS).dropna(subset=["text", "label"])
    modelo = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("clf", LogisticRegression(max_iter=1000, C=2.0)),
        ]
    )
    modelo.fit(tabla["text"], tabla["label"])

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    ruta_modelo = CARPETA_SALIDA / "nlp_intent_model.joblib"
    joblib.dump(modelo, ruta_modelo)
    print(
        f"Modelo guardado en: {ruta_modelo} "
        f"({len(tabla)} ejemplos, {len(modelo.classes_)} clases)"
    )


if __name__ == "__main__":
    main()
