import json

import pytest

from rageval.generators import OpenAICompatGenerator, SimulatedGenerator


def test_simulated_picks_best_grounded_sentence():
    gen = SimulatedGenerator()
    ctx = ["O galpão abre às 6h. A feira acontece no último domingo do mês."]
    assert gen.answer("Quando acontece a feira?", ctx) == "A feira acontece no último domingo do mês."


def test_simulated_hallucinates_without_grounding_and_is_deterministic():
    gen = SimulatedGenerator()
    a = gen.answer("Qual a cor do portão?", ["Texto sobre compostagem."])
    assert a == gen.answer("Qual a cor do portão?", ["Texto sobre compostagem."])
    assert "compostagem" not in a.lower()


def test_llm_from_env_requires_url_and_model():
    with pytest.raises(RuntimeError):
        OpenAICompatGenerator.from_env({})
    gen = OpenAICompatGenerator.from_env({"LLM_BASE_URL": "https://llm.example.com/v1", "LLM_MODEL": "modelo-a"})
    assert gen.model == "modelo-a" and gen.api_key == ""


def test_llm_builds_request_with_numbered_sources():
    seen = {}

    def fake_opener(req, timeout):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["body"] = json.loads(req.data)
        return json.dumps({"choices": [{"message": {"content": " Resposta [1]. "}}]}).encode()

    gen = OpenAICompatGenerator("https://llm.example.com/v1/", "modelo-b", "chave-de-teste", opener=fake_opener)
    assert gen.answer("Pergunta?", ["fonte um", "fonte dois"]) == "Resposta [1]."
    assert seen["url"] == "https://llm.example.com/v1/chat/completions"
    assert seen["auth"] == "Bearer chave-de-teste"
    user = seen["body"]["messages"][1]["content"]
    assert "[1] fonte um" in user and "[2] fonte dois" in user
    assert seen["body"]["temperature"] == 0
