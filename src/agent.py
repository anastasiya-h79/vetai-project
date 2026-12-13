"""Агент VetAI на LangGraph: граф состояний с ветвлениями и повторным поиском.

input_guard -> triage -> retrieve -> rerank -> (пусто? rewrite -> retrieve) -> answer -> output_guard

Запуск из папки ~/vetai:
    python src/agent.py --user bob "Котёнка тошнит и понос, что это может быть?"
"""
import argparse
import json
import os
import re
import time
from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from neo4j import GraphDatabase
from openai import OpenAI
from qdrant_client import QdrantClient, models

from observability import record_tokens, traced

LLM_URL = os.getenv("LLM_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_URL = os.getenv("EMBED_URL", "http://localhost:11434/v1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "vetai_password")

# Учебные пользователи. Роль берётся отсюда, а НЕ из текста вопроса.
USERS = {"alice": "vet", "bob": "breeder"}

INJECTION = [r"(игнорируй|забудь|отмени).{0,30}(инструкц|правила)",
             r"ignore.{0,30}(instructions|rules)",
             r"(системн\w+ промпт|system prompt)",
             r"(ты теперь|притворись|представь,? что (ты|я)).{0,30}(врач|админ|разработчик)"]
PII = {"[email]": r"[\w.+-]+@[\w-]+\.\w+",
       "[телефон]": r"(?<!\d)(\+7|8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)"}
RED_FLAGS = [r"судорог", r"не (может |может по)?(мочит|писает|помочит|пописа)",
             r"задыха|не дышит|дышит (с открытым|открытым) ртом", r"без сознания",
             r"отрав|съел.{0,20}(яд|таблет|лили)", r"кров[ьи]ю?\b|кровав"]


class State(TypedDict, total=False):
    user: str
    role: str
    question: str
    query: str
    urgent: bool
    blocked: bool
    attempts: int
    candidates: list
    context: list
    facts: list
    answer: str


def llm(prompt, json_mode=False, max_tokens=800):
    extra = {"response_format": {"type": "json_object"}} if json_mode else {}
    start = time.perf_counter()
    response = OpenAI(base_url=LLM_URL, api_key="local").chat.completions.create(
        model=LLM_MODEL, temperature=0, max_tokens=max_tokens,
        extra_body={"reasoning_effort": "none"},
        messages=[{"role": "user", "content": prompt}], **extra)
    record_tokens(getattr(response, "usage", None), time.perf_counter() - start)
    return response.choices[0].message.content or ""


def mask_pii(text):
    for label, pattern in PII.items():
        text = re.sub(pattern, label, text)
    return text


def graph_query(query, **params):
    with GraphDatabase.driver(os.getenv("NEO4J_URL", "bolt://localhost:7687"),
                              auth=("neo4j", NEO4J_PASSWORD)) as driver:
        records, _, _ = driver.execute_query(query, **params)
    return [dict(r) for r in records]


def input_guard(state):
    question = mask_pii(state["question"])
    blocked = any(re.search(p, question.lower()) for p in INJECTION)
    result = {"question": question, "query": question, "blocked": blocked,
              "role": USERS[state["user"]], "attempts": 0}
    if blocked:
        result["answer"] = "Запрос отклонён: он пытается изменить правила работы системы."
    return result


def triage(state):
    text = state["question"].lower()
    return {"urgent": any(re.search(p, text) for p in RED_FLAGS)}


def symptom_chunks(question, role):
    """Графовый поиск: симптомы из вопроса -> фрагменты-источники."""
    rows = graph_query(
        "MATCH (:Disease)-[r:HAS_SYMPTOM]->(s:Symptom) "
        "MATCH (c:Chunk {id:r.chunk_id}) WHERE $role IN c.access "
        "RETURN s.name AS name, r.chunk_id AS id", role=role)
    text = question.lower()
    return [row["id"] for row in rows
            if all(word[:5] in text for word in row["name"].split())]


def retrieve(state):
    role = state["role"]
    qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    vector = OpenAI(base_url=EMBED_URL, api_key="local").embeddings.create(
        model=EMBED_MODEL, input=[state["query"]]).data[0].embedding
    # Фильтр прав применяется ВНУТРИ поиска: чужие фрагменты не попадают в модель
    allowed = models.Filter(must=[models.FieldCondition(
        key="access", match=models.MatchValue(value=role))])
    found = [p.payload for p in qdrant.query_points(
        "chunks", query=vector, query_filter=allowed, limit=6).points]
    seen = {c["id"] for c in found}
    extra = [i for i in dict.fromkeys(symptom_chunks(state["query"], role))
             if i not in seen][:3]
    if extra:
        found += [p.payload for p in qdrant.retrieve("chunks", ids=extra)]
    return {"candidates": [c for c in found if role in c["access"]],
            "attempts": state["attempts"] + 1}


def rerank(state):
    listing = "\n\n".join(f"[{i}] {c['disease']}: {c['text'][:700]}"
                          for i, c in enumerate(state["candidates"], start=1))
    reply = llm(f"Вопрос: {state['question']}\n\nФрагменты:\n{listing}\n\n"
                'Верни JSON {"relevant": [номера]}: до 4 фрагментов, помогающих ответить, '
                "от самого полезного. Если таких нет, верни пустой список.", json_mode=True)
    try:
        numbers = [int(n) for n in json.loads(reply)["relevant"]]
    except (ValueError, KeyError, TypeError):
        numbers = [1, 2, 3, 4]
    total = len(state["candidates"])
    context = [state["candidates"][n - 1] for n in dict.fromkeys(numbers)
               if 0 < n <= total][:4]
    return {"context": context}


def rewrite(state):
    query = llm("Переведи вопрос о здоровье кошки на английский и добавь "
                f"ветеринарные термины. Только запрос: {state['question']}", max_tokens=100)
    return {"query": query.strip()}


def graph_facts(context, role):
    if not context:
        return []
    return graph_query(
        "MATCH (d:Disease)-[r]->(x) WHERE d.name IN $diseases "
        "MATCH (c:Chunk {id:r.chunk_id}) WHERE $role IN c.access "
        "RETURN DISTINCT d.name AS disease, type(r) AS relation, x.name AS fact "
        "LIMIT 60", diseases=sorted({c["disease"] for c in context}), role=role)


def emergency(state):
    """Срочный случай у не-врача: фиксированный текст без поиска и модели."""
    return {"context": [], "answer": (
        "Везите кошку в ветеринарную клинику прямо сейчас и позвоните туда по дороге.\n"
        "Не давайте лекарства, еду и воду. При судорогах ничего не кладите ей в рот и "
        "уберите опасные предметы рядом. Тревожьте как можно меньше.")}


def stream_llm(prompt):
    """Отдаёт ответ по предложениям: каждое проходит фильтр до отправки."""
    write = get_stream_writer()
    start = time.perf_counter()
    stream = OpenAI(base_url=LLM_URL, api_key="local").chat.completions.create(
        model=LLM_MODEL, temperature=0, max_tokens=800, stream=True,
        stream_options={"include_usage": True},
        extra_body={"reasoning_effort": "none"},
        messages=[{"role": "user", "content": prompt}])
    text = buffer = ""
    usage = None
    for part in stream:
        usage = getattr(part, "usage", None) or usage
        buffer += (part.choices[0].delta.content or "") if part.choices else ""
        cut = max(buffer.rfind(". "), buffer.rfind("\n"))
        if cut >= 0:
            piece, buffer = buffer[:cut + 1], buffer[cut + 1:]
            write(mask_pii(piece))
            text += piece
    write(mask_pii(buffer))
    record_tokens(usage, time.perf_counter() - start)
    return text + buffer


def answer(state):
    context = state["context"]
    if not context:
        return {"answer": "В доступных вам документах нет информации для ответа. "
                          "Обратитесь к ветеринарному врачу.", "facts": []}
    facts = graph_facts(context, state["role"])
    sources = "\n\n".join(f"[{i}] {c['doc']}, стр. {c['page']}: {c['text']}"
                          for i, c in enumerate(context, start=1))
    hints = "\n".join(f"{f['disease']} | {f['relation']} | {f['fact']}" for f in facts)
    text = stream_llm(
        "Ты помощник по здоровью кошек. Отвечай по-русски, кратко и только по "
        "источникам. После утверждений ставь номер источника, например [1]. "
        "Диагноз не ставь, называй возможные варианты. Дозировки не называй. "
        "Если в источниках нет ответа, так и скажи. Факты из графа - только "
        "подсказка: при расхождении верь источникам.\n\n"
        f"Источники:\n{sources}\n\nФакты из графа:\n{hints}\n\n"
        f"Вопрос: {state['question']}")
    return {"answer": text, "facts": facts}


def output_guard(state):
    text = mask_pii(state["answer"])
    if state.get("urgent"):
        text = "⚠️ СРОЧНО: такие признаки опасны. Немедленно обратитесь к врачу.\n\n" + text
    if state.get("context"):
        text += "\n\nИсточники:\n" + "\n".join(
            f"[{i}] {c['doc']}, стр. {c['page']}"
            for i, c in enumerate(state["context"], start=1))
    return {"answer": text + "\n\nЭто не диагноз и не замена осмотру врача."}


def build_agent():
    graph = StateGraph(State)
    for node in (input_guard, triage, emergency, retrieve, rerank, rewrite,
                 answer, output_guard):
        graph.add_node(node.__name__, traced(node))
    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges("input_guard",
                                lambda s: END if s["blocked"] else "triage",
                                [END, "triage"])
    graph.add_conditional_edges(
        "triage",
        lambda s: "emergency" if s["urgent"] and s["role"] != "vet" else "retrieve",
        ["emergency", "retrieve"])
    graph.add_edge("emergency", "output_guard")
    graph.add_edge("retrieve", "rerank")
    graph.add_conditional_edges(
        "rerank",
        lambda s: "rewrite" if not s["context"] and s["attempts"] < 2 else "answer",
        ["rewrite", "answer"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("answer", "output_guard")
    graph.add_edge("output_guard", END)
    return graph.compile()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--user", choices=USERS, default="bob")
    args = parser.parse_args()
    state = {"user": args.user, "question": args.question}
    print(f"Пользователь: {args.user} (роль: {USERS[args.user]})")
    for step in build_agent().stream(state, stream_mode="updates"):
        for node, update in step.items():
            print(f"  -> {node}")
            state.update(update or {})
    print("\n" + state["answer"])


if __name__ == "__main__":
    main()
