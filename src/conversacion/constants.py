# Mensajes cortos de agradecimiento o cierre
THANKS_MESSAGES = {
    "gracias",
    "muchas gracias",
    "mil gracias",
    "ok",
    "okey",
    "okay",
    "va",
    "listo",
    "entendido",
    "perfecto",
    "sale",
    "ya quedo",
    "ya quedó",
}

# Frases cuando el usuario cambia de cultivo
CROP_PIVOT_PATTERNS = (
    r"\bhablemos del?\s+(chile|ají|aji|tomate|jitomate)\b",
    r"\bahora\s+(?:es|con|en|cambiemos\s+a|pasemos\s+a)\s+(chile|tomate|jitomate)\b",
    r"\bcamb(?:ia|iemos|io)\s+(?:a|de)?\s*(?:cultivo|tema|planta)?\s*(chile|ají|aji|tomate|jitomate)?\b",
    r"\botro\s+(?:cultivo|lote|caso)\b",
)

# Frases para reiniciar la conversacion
RESET_PATTERNS = (
    "empezar de cero",
    "empezamos de cero",
    "reiniciar",
    "reset",
    "nueva consulta",
    "olvida lo anterior",
)

# Temas fuera de agricultura
OFFTOPIC_PATTERNS = (
    "chiste",
    "futbol",
    "fútbol",
    "película",
    "pelicula",
    "bitcoin",
    "cripto",
    "horóscopo",
    "horoscopo",
    "receta de pastel",
)

# Palabras clave para detectar preguntas de triaje respondidas
FACT_TOKENS = {
    "posicion": (
        "hoja",
        "abajo",
        "inferior",
        "superior",
        "brote",
        "tallo",
        "raíz",
        "raiz",
        "fruto",
    ),
    "patron": (
        "anillo",
        "círculo",
        "circulo",
        "mancha",
        "perfor",
        "amarill",
        "marchit",
        "bolita",
        "cafe",
        "enroll",
    ),
    "humedad": ("humedad", "riego", "lluvia", "rocío", "rocio", "mojad"),
}

# Sinonimos por cultivo
SYNONYM_MAP = {
    ("tomate", "antracnosis"): "podredumbre_por_colletotrichum",
    ("chile", "antracnosis"): "chile_antracnosis",
}
