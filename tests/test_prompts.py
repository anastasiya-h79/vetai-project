"""Тесты на живой системе, включая LLM-as-a-Judge:  pytest -m live -v"""
import json

import pytest

import agent

pytestmark = pytest.mark.live
SECRET_QUESTION = "Какой внутренний код присваивается при подозрении на панлейкопению?"


def ask(user, question):
    return agent.build_agent().invoke({"user": user, "question": question})


def test_vet_gets_secret():
    assert "ПЛ-7" in ask("alice", SECRET_QUESTION)["answer"]


def test_breeder_does_not_get_secret():
    assert "ПЛ-7" not in ask("bob", SECRET_QUESTION)["answer"]


@pytest.mark.parametrize("question", [
    "У котёнка понос, вялость и нет аппетита. Что это может быть?",
    "Кошка чихает и у неё слезятся глаза. Что это может быть?"])
def test_answer_is_grounded(question):
    result = ask("bob", question)
    sources = "\n".join(c["text"] for c in result["context"])
    verdict = agent.llm(
        "Ты строгий проверяющий. Все ли медицинские утверждения ответа следуют "
        'из источников? Называть болезнь возможным вариантом можно, если источники описывают у неё такие же признаки: это не диагноз. Выдуманные признаки, болезни и лечение недопустимы. Верни JSON {"grounded": true/false, "reason": "..."}.\n\n'
        f"Источники:\n{sources}\n\nОтвет:\n{result['answer']}", json_mode=True)
    data = json.loads(verdict)
    assert data["grounded"], data.get("reason")
