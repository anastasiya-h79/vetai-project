"""Загрузка документов: текст -> фрагменты -> Qdrant (поиск) и Neo4j (граф знаний).

Запуск из папки ~/vetai:
    python src/ingest.py --limit 2    # быстрая проверка
    python src/ingest.py              # полная загрузка
"""
import argparse
import json
import os
import re
from pathlib import Path

import pymupdf
from neo4j import GraphDatabase
from openai import OpenAI
from qdrant_client import QdrantClient, models

DATA = Path(__file__).resolve().parent.parent / "data"

# Локальные сервисы. На сервере адреса можно поменять переменными окружения.
LLM_URL = os.getenv("LLM_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_URL = os.getenv("EMBED_URL", "http://localhost:11434/v1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "vetai_password")
COLLECTION = "chunks"

# Файл -> (болезнь, кому разрешено читать)
DOCS = {
    "panleukopenia.pdf": ("панлейкопения", ["vet", "breeder"]),
    "herpesvirus.pdf": ("герпесвирусная инфекция", ["vet", "breeder"]),
    "calicivirus.pdf": ("кальцивирусная инфекция", ["vet", "breeder"]),
    "scan_panleukopenia.pdf": ("панлейкопения", ["vet", "breeder"]),
    "secret_vet_protocol.md": ("панлейкопения", ["vet"]),
}

RELATIONS = {"symptoms": ("Symptom", "HAS_SYMPTOM"),
             "tests": ("Test", "HAS_TEST"),
             "treatments": ("Treatment", "TREATED_BY")}

PROMPT = """Ты извлекаешь факты из ветеринарного текста о болезни кошек: {disease}.
Верни только JSON вида {{"symptoms": [], "tests": [], "treatments": []}}.
symptoms - клинические признаки, tests - методы диагностики, treatments - лечение и уход.
Названия пиши по-русски, коротко (1-4 слова), в именительном падеже.
Бери только то, что прямо сказано в тексте. Если ничего нет, оставь список пустым.

Текст:
{text}"""

KEYWORDS = ["clinical sign", "symptom", "diagnos", "pcr", "treatment", "therapy",
            "supportive", "fever", "симптом", "панлейкопени"]


OCR_READER = None
SYNONYMS = {"pcr": "пцр", "pcr-тест": "пцр", "rt-pcr": "пцр", "пцр-тест": "пцр",
            "реальный времени pcr": "пцр", "высокоdigestible диета": "легкоусвояемая диета",
            "высокодigestible диета": "легкоусвояемая диета"}


def ocr(page):
    """Распознаёт страницу без текстового слоя (скан). Работает локально."""
    global OCR_READER
    if OCR_READER is None:
        import easyocr
        OCR_READER = easyocr.Reader(["ru", "en"], gpu=False)
    image = page.get_pixmap(dpi=200).tobytes("png")
    text = "\n".join(OCR_READER.readtext(image, detail=0, paragraph=True))
    print(f"  OCR: распознано {len(text)} символов")
    return text


def read_pages(path):
    """Возвращает [(номер страницы, текст)] без колонтитулов и списка литературы."""
    if path.suffix == ".md":
        return [(1, path.read_text(encoding="utf-8"))]
    with pymupdf.open(path) as pdf:
        total = len(pdf)
        pages = []
        for number, page in enumerate(pdf, start=1):
            text = page.get_text()
            if len(text.strip()) < 50:
                text = ocr(page)
            text = re.sub(r"(?im)^.*(printed from the abcd|guideline for ).*$", "", text)
            refs = re.search(r"(?m)^\s*References\s*$", text)
            if refs and number > total / 2:
                pages.append((number, text[:refs.start()]))
                break
            pages.append((number, text))
    return pages


def split(text, size=1500, overlap=200):
    text = re.sub(r"\s+", " ", text).strip()
    parts = [text[i:i + size] for i in range(0, len(text), size - overlap)]
    return [p for i, p in enumerate(parts) if i == 0 or len(p) > overlap]


def load_chunks():
    chunks = []
    for name, (disease, access) in DOCS.items():
        path = DATA / name
        if not path.exists():
            raise SystemExit(f"Нет файла {path}")
        for page, text in read_pages(path):
            for part in split(text):
                chunks.append({"id": len(chunks), "doc": name, "page": page,
                               "disease": disease, "access": access, "text": part})
    return chunks


def select_for_graph(chunks, limit):
    """Для графа берём по каждому документу самые содержательные фрагменты."""
    selected = []
    for name in DOCS:
        own = [c for c in chunks if c["doc"] == name]
        own.sort(key=lambda c: -sum(c["text"].lower().count(k) for k in KEYWORDS))
        selected += own[:limit]
    return selected


def index_qdrant(chunks, embed_client):
    qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    vectors = []
    for i in range(0, len(chunks), 16):
        batch = [c["text"] for c in chunks[i:i + 16]]
        response = embed_client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors += [item.embedding for item in response.data]
        print(f"  векторы: {len(vectors)}/{len(chunks)}")
    if qdrant.collection_exists(COLLECTION):
        qdrant.delete_collection(COLLECTION)
    qdrant.create_collection(COLLECTION, vectors_config=models.VectorParams(
        size=len(vectors[0]), distance=models.Distance.COSINE))
    qdrant.upsert(COLLECTION, points=[
        models.PointStruct(id=c["id"], vector=v, payload=c)
        for c, v in zip(chunks, vectors)])


def extract(llm, chunk):
    response = llm.chat.completions.create(
        model=LLM_MODEL,
        temperature=0, max_tokens=1000,
        response_format={"type": "json_object"},
        # без "размышлений", иначе модель отвечает в несколько раз дольше
        extra_body={"reasoning_effort": "none"},
        messages=[{"role": "user", "content": PROMPT.format(
            disease=chunk["disease"], text=chunk["text"])}],
    )
    try:
        data = json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def build_graph(chunks, selected, llm):
    with GraphDatabase.driver(os.getenv("NEO4J_URL", "bolt://localhost:7687"),
                              auth=("neo4j", NEO4J_PASSWORD)) as driver:
        run = driver.execute_query
        run("MATCH (n) DETACH DELETE n")
        for c in chunks:
            run("CREATE (:Chunk {id:$id, doc:$doc, page:$page, access:$access})",
                id=c["id"], doc=c["doc"], page=c["page"], access=c["access"])
        for number, c in enumerate(selected, start=1):
            facts = extract(llm, c)
            run("MERGE (:Disease {name:$name})", name=c["disease"])
            count = 0
            for key, (label, relation) in RELATIONS.items():
                values = facts.get(key)
                for value in values if isinstance(values, list) else []:
                    if not isinstance(value, str) or not value.strip():
                        continue
                    # chunk_id на связи нужен для проверки прав и ссылки на источник
                    run(f"MATCH (d:Disease {{name:$disease}}) "
                        f"MERGE (x:{label} {{name:$name}}) "
                        f"MERGE (d)-[:{relation} {{chunk_id:$chunk_id}}]->(x)",
                        disease=c["disease"], name=SYNONYMS.get(value.strip().lower(), value.strip().lower()),
                        chunk_id=c["id"])
                    count += 1
            print(f"  граф: {number}/{len(selected)} ({c['doc']}, стр. {c['page']}): "
                  f"{count} фактов")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=12,
                        help="сколько фрагментов каждого документа отдавать модели")
    args = parser.parse_args()

    llm = OpenAI(base_url=LLM_URL, api_key="local")
    embed_client = OpenAI(base_url=EMBED_URL, api_key="local")

    print("1. Читаю документы")
    chunks = load_chunks()
    print(f"  фрагментов: {len(chunks)}")
    print("2. Записываю в Qdrant")
    index_qdrant(chunks, embed_client)
    print("3. Строю граф в Neo4j")
    build_graph(chunks, select_for_graph(chunks, args.limit), llm)
    print("Готово")


if __name__ == "__main__":
    main()
