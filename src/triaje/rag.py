from pathlib import Path

CARPETA_FICHAS = Path(__file__).resolve().parents[2] / "base_conocimiento"
KB_DIR = CARPETA_FICHAS  # alias usado por kb_matcher.py
LLAVES_CONOCIDAS = {"id", "crop", "disease", "agent", "source"}

_CACHE_FICHAS: dict[str, dict] | None = None
_SELLO_CACHE: tuple[int, int] | None = None


def parse_md(path: Path) -> dict:
    # Lee el encabezado y el texto de una ficha Markdown
    texto = path.read_text(encoding="utf-8")
    datos = {
        "id": path.stem,
        "crop": "desconocido",
        "disease": path.stem,
        "source": "Fuente local",
    }
    preguntas: list[str] = []
    cuerpo = texto

    if texto.startswith("---"):
        partes = texto.split("---", 2)
        if len(partes) == 3:
            encabezado, cuerpo = partes[1], partes[2]
            en_preguntas = False
            for linea in encabezado.splitlines():
                limpia = linea.strip()
                if not limpia:
                    continue
                if limpia.startswith("- "):
                    opcion = limpia[2:].strip().strip('"').strip("'")
                    if en_preguntas:
                        preguntas.append(opcion)
                elif ":" in limpia:
                    llave, valor = limpia.split(":", 1)
                    llave = llave.strip()
                    valor = valor.strip().strip('"').strip("'")
                    if llave == "triage_questions":
                        en_preguntas = True
                    else:
                        en_preguntas = False
                        if llave in LLAVES_CONOCIDAS or llave not in datos:
                            datos[llave] = valor

    return {**datos, "triage_questions": preguntas, "body": cuerpo.strip()}


def _sello_carpeta() -> tuple[int, int]:
    if not CARPETA_FICHAS.exists():
        return (0, 0)
    archivos = list(CARPETA_FICHAS.rglob("*.md"))
    ultima_mod = max((p.stat().st_mtime_ns for p in archivos), default=0)
    return (len(archivos), ultima_mod)


def _cargar_indice() -> dict[str, dict]:
    global _CACHE_FICHAS, _SELLO_CACHE
    sello = _sello_carpeta()
    if _CACHE_FICHAS is not None and _SELLO_CACHE == sello:
        return _CACHE_FICHAS

    indice: dict[str, dict] = {}
    if CARPETA_FICHAS.exists():
        for ruta in CARPETA_FICHAS.rglob("*.md"):
            ficha = parse_md(ruta)
            id_ficha = str(ficha.get("id", "")).strip().lower()
            if id_ficha:
                indice[id_ficha] = ficha

    _CACHE_FICHAS = indice
    _SELLO_CACHE = sello
    return _CACHE_FICHAS


def reload_kb_cache() -> None:
    global _CACHE_FICHAS, _SELLO_CACHE
    _CACHE_FICHAS = None
    _SELLO_CACHE = None


def get_doc_by_id(doc_id: str) -> dict:
    if not CARPETA_FICHAS.exists():
        return {
            "id": doc_id,
            "source": "Sin base de conocimiento",
            "triage_questions": [
                "En que parte de la planta (hoja, tallo o fruto) ves el sintoma?"
            ],
            "body": "Agrega fichas Markdown en base_conocimiento/ para respuestas fundamentadas.",
        }

    ficha = _cargar_indice().get((doc_id or "").strip().lower())
    if ficha is not None:
        return ficha

    return {
        "id": doc_id,
        "source": "Sin ficha registrada",
        "triage_questions": ["El sintoma empezo en hojas bajas o en brotes nuevos?"],
        "body": "Describe color, forma de las manchas, humedad y si hay insectos visibles.",
    }
