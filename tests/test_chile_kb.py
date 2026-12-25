from src.triage.rag import reload_kb_cache, get_doc_by_id
from src.conversation.composer import clear_alias_cache, compose_turn


def test_chile_alias_disambiguation():
    reload_kb_cache()
    clear_alias_cache()

    res_chile = compose_turn(
        message="tiene antracnosis",
        nlp_result={
            "intent": "consulta_general",
            "confidence": 0.2,
            "needs_triage": True,
        },
        conv_state={
            "active_intent": None,
            "collected_facts": {},
            "answered_triage": [],
        },
        history=[],
        crop="chile",
    )
    assert res_chile["intent"] == "chile_antracnosis"
    assert res_chile["crop"] == "chile"

    res_tomate = compose_turn(
        message="tiene antracnosis",
        nlp_result={
            "intent": "consulta_general",
            "confidence": 0.2,
            "needs_triage": True,
        },
        conv_state={
            "active_intent": None,
            "collected_facts": {},
            "answered_triage": [],
        },
        history=[],
        crop="tomate",
    )
    assert res_tomate["intent"] == "podredumbre_por_colletotrichum"
    assert res_tomate["crop"] == "tomate"


def test_chile_treatment_and_pivot():
    doc = get_doc_by_id("chile_mosca_blanca")
    assert doc is not None

    res_trat = compose_turn(
        message="¿qué hago y qué dosis recomiendas?",
        nlp_result={
            "intent": "consulta_general",
            "confidence": 0.2,
            "needs_triage": False,
        },
        conv_state={
            "active_intent": "chile_mosca_blanca",
            "collected_facts": {"cultivo": "chile"},
            "answered_triage": [],
        },
        history=[
            {
                "role": "assistant",
                "content": "Caso vinculado",
                "intent": "chile_mosca_blanca",
            }
        ],
        crop="chile",
    )
    assert res_trat["intent"] == "chile_mosca_blanca"
    assert "Plan de acción escalonado" in res_trat["reply"]

    res_pivot = compose_turn(
        message="ahora hablemos del tomate",
        nlp_result={
            "intent": "consulta_general",
            "confidence": 0.5,
            "needs_triage": True,
        },
        conv_state={
            "active_intent": "chile_mosca_blanca",
            "collected_facts": {"cultivo": "chile"},
            "answered_triage": ["posicion"],
        },
        history=[],
        crop="chile",
    )
    assert res_pivot["crop"] == "tomate"
    assert res_pivot["answered_triage"] == []
