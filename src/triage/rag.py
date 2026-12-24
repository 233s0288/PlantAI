from pathlib import Path

KB_DIR = Path(__file__).resolve().parents[2] / "knowledge_base"
KNOWN_KEYS = {"id", "crop", "disease", "agent", "source"}

_DOC_CACHE: dict[str, dict] | None = None
_CACHE_STAMP: tuple[int, int] | None = None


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


def _kb_stamp() -> tuple[int, int]:
    if not KB_DIR.exists():
        return (0, 0)
    files = list(KB_DIR.rglob("*.md"))
    latest_ns = max((p.stat().st_mtime_ns for p in files), default=0)
    return (len(files), latest_ns)


def _load_index() -> dict[str, dict]:
    global _DOC_CACHE, _CACHE_STAMP
    stamp = _kb_stamp()
    if _DOC_CACHE is not None and _CACHE_STAMP == stamp:
        return _DOC_CACHE

    index: dict[str, dict] = {}
    if KB_DIR.exists():
        for path in KB_DIR.rglob("*.md"):
            doc = parse_md(path)
            doc_id = str(doc.get("id", "")).strip().lower()
            if doc_id:
                index[doc_id] = doc

    _DOC_CACHE = index
    _CACHE_STAMP = stamp
    return _DOC_CACHE


def reload_kb_cache() -> None:
    global _DOC_CACHE, _CACHE_STAMP
    _DOC_CACHE = None
    _CACHE_STAMP = None


def get_doc_by_id(doc_id: str) -> dict:
    if not KB_DIR.exists():
        return {
            "id": doc_id,
            "source": "Sin base de conocimiento",
            "triage_questions": [
                "¿En qué parte de la planta (hoja, tallo o fruto) ves el síntoma?"
            ],
            "body": "Agrega fichas Markdown en knowledge_base/ para habilitar respuestas fundamentadas.",
        }

    doc = _load_index().get((doc_id or "").strip().lower())
    if doc is not None:
        return doc

    return {
        "id": doc_id,
        "source": "Sin ficha registrada",
        "triage_questions": ["¿El síntoma empezó en hojas bajas o en brotes nuevos?"],
        "body": "Describe color, forma de las manchas, humedad y si hay insectos visibles.",
    }
