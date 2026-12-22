from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "datasets/processed/nlp_train.csv"
OUT_DIR = ROOT_DIR / "models/nlp"

def main() -> None:
    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "label"])
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("clf", LogisticRegression(max_iter=1000, C=2.0)),
    ])
    pipeline.fit(df["text"], df["label"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUT_DIR / "nlp_intent_model.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Modelo guardado en: {model_path} ({len(df)} ejemplos, {len(pipeline.classes_)} clases)")

if __name__ == "__main__":
    main()
