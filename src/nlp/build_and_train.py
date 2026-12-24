import re
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parents[2]
KB_DIR = ROOT_DIR / "knowledge_base"
DATA_PATH = ROOT_DIR / "datasets/processed/nlp_train.csv"
OUT_DIR = ROOT_DIR / "models/nlp"

GENERAL_EXAMPLES = [
    "hola",
    "necesito ayuda con mi planta",
    "mi cultivo se ve mal",
    "tengo una plaga pero no se cual es",
    "que enfermedad tiene mi planta",
    "me puedes ayudar a diagnosticar",
    "las hojas se ven raras",
    "no se que le pasa a mi cultivo",
]

def parse_md(path: Path) -> tuple[str | None, list[str]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    parts = re.split(r"^---\s*$", text, maxsplit=2, flags=re.MULTILINE)
    if len(parts) < 3:
        return None, []

    frontmatter, body = parts[1], parts[2]
    m_id = re.search(r"^id:\s*(.+)$", frontmatter, flags=re.MULTILINE)
    if not m_id:
        return None, []

    label = m_id.group(1).strip().strip('"').strip("'")
    samples: list[str] = []

    m_disease = re.search(r"^disease:\s*(.+)$", frontmatter, flags=re.MULTILINE)
    if m_disease:
        samples.append(m_disease.group(1).strip().strip('"').strip("'"))

    for q in re.findall(r'^\s*-\s*"?([^"\n]+)"?\s*$', frontmatter, flags=re.MULTILINE):
        q = q.strip()
        if len(q) > 10:
            samples.append(q)

    for section in ("Localización", "Síntomas y signos", "Condiciones predisponentes"):
        m_sec = re.search(
            rf"\*\*{section}:\*\*\s*(.+?)(?=\n\s*-\s*\*\*|\Z)",
            body,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if m_sec:
            content = re.sub(r"\s+", " ", m_sec.group(1)).strip()
            if content:
                samples.append(content)
                for chunk in re.split(r"[.;,]", content):
                    chunk = chunk.strip()
                    if len(chunk) >= 18:
                        samples.append(chunk)

    return label, samples

def main() -> None:
    rows: list[dict[str, str]] = []

    for crop_folder in ("tomate", "chile"):
        folder = KB_DIR / crop_folder
        if not folder.exists():
            print(f"Aviso: no se encontró {folder}")
            continue
        for md_file in sorted(folder.rglob("*.md")):
            label, samples = parse_md(md_file)
            if not label:
                continue

            if crop_folder == "chile" and not label.startswith("chile_"):
                label = f"chile_{label}"

            for s in samples:
                rows.append({"text": s, "label": label})

    for g in GENERAL_EXAMPLES:
        rows.append({"text": g, "label": "consulta_general"})

    df = pd.DataFrame(rows).drop_duplicates().dropna(subset=["text", "label"])
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False, encoding="utf-8")
    print(f"CSV generado en: {DATA_PATH} ({len(df)} ejemplos, {df['label'].nunique()} clases)")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("clf", LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced")),
    ])
    pipeline.fit(df["text"], df["label"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUT_DIR / "nlp_intent_model.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Modelo guardado en: {model_path}")
    print("Clases entrenadas:", list(pipeline.classes_))

if __name__ == "__main__":
    main()