from pathlib import Path

KB_DIR = Path(__file__).resolve().parents[2] / "knowledge_base"
KNOWN_KEYS = {"id", "crop", "disease", "agent", "source"}

def parse_md(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    meta = {
        "id": path.stem,
        "crop": "desconocido",
        "disease": path.stem,
        "source": "Fuente local",
    }
    questions: list[str] = []
    body = text

    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            header, body = parts[1], parts[2]
            in_questions = False
            for line in header.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("- "):
                    item = stripped[2:].strip().strip('"').strip("'")
                    if in_questions:
                        questions.append(item)
                elif ":" in stripped:
                    k, v = stripped.split(":", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k == "triage_questions":
                        in_questions = True
                    else:
                        in_questions = False
                        if k in KNOWN_KEYS or k not in meta:
                            meta[k] = v

    return {**meta, "triage_questions": questions, "body": body.strip()}

def get_doc_by_id(doc_id: str) -> dict:
    if not KB_DIR.exists():
        return {
            "id": doc_id,
            "source": "Sin base de conocimiento",
            "triage_questions": ["¿En qué parte de la planta (hoja, tallo o fruto) ves el síntoma?"],
            "body": "Agrega fichas Markdown en knowledge_base/ para habilitar respuestas fundamentadas.",
        }
    for path in KB_DIR.rglob("*.md"):
        doc = parse_md(path)
        if doc["id"].lower() == doc_id.lower():
            return doc
    return {
        "id": doc_id,
        "source": "Sin ficha registrada",
        "triage_questions": ["¿El síntoma empezó en hojas bajas o en brotes nuevos?"],
        "body": "Describe color, forma de las manchas, humedad y si hay insectos visibles.",
    }
