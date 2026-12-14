"""Нагрузочный тест VetAI. Запуск на сервере из ~/vetai:  python3 scripts/loadtest.py"""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path

URL = "http://localhost:8000/ask"
QUESTIONS = ["У котёнка понос и вялость, что это может быть?",
             "Кошка чихает и у неё слезятся глаза, что это может быть?",
             "Как диагностируют панлейкопению?",
             "Какие признаки кальцивирусной инфекции?"]


def ask(number):
    """Возвращает (секунды до первого фрагмента, полное время, успех)."""
    body = json.dumps({"user": "bob", "password": "breed123",
                       "question": QUESTIONS[number % len(QUESTIONS)]}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    start = time.perf_counter()
    first, ok = None, False
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            for line in response:
                event = json.loads(line)
                if "token" in event and first is None:
                    first = time.perf_counter() - start
                if "answer" in event:
                    ok = "Внутренняя ошибка" not in event["answer"]
    except Exception as error:
        print("  ошибка:", error)
    return first, time.perf_counter() - start, ok


def percentile(values, share):
    values = sorted(values)
    return values[ceil(share * len(values)) - 1] if values else 0.0


def main():
    ask(0)  # прогрев: первый запрос всегда медленнее
    rows = ["| Параллельных | Запросов | Ошибок | RPS | p50, с | p95, с | "
            "До первого фрагмента p50, с |", "|---|---|---|---|---|---|---|"]
    for users in (1, 4, 8, 16):
        total = max(12, users * 3)
        start = time.perf_counter()
        with ThreadPoolExecutor(users) as pool:
            results = list(pool.map(ask, range(total)))
        duration = time.perf_counter() - start
        good = [r for r in results if r[2]]
        times = [r[1] for r in good]
        firsts = [r[0] for r in good if r[0] is not None]
        rows.append(f"| {users} | {total} | {total - len(good)} | "
                    f"{len(good) / duration:.2f} | {percentile(times, 0.5):.1f} | "
                    f"{percentile(times, 0.95):.1f} | {percentile(firsts, 0.5):.1f} |")
        print(rows[-1])
    report = ("# Нагрузочный отчёт\n\nСервер: 8 vCPU, 32 ГБ RAM, RTX 4090 24 ГБ. "
              "vLLM, Qwen3-8B-AWQ.\nЗапросы: 4 типовых вопроса по кругу, роль breeder. "
              "Выборки небольшие, p95 ориентировочный.\n\n" + "\n".join(rows) + "\n")
    Path("docs").mkdir(exist_ok=True)
    Path("docs/LOAD_TEST.md").write_text(report, encoding="utf-8")
    print("\nОтчёт: docs/LOAD_TEST.md")


if __name__ == "__main__":
    main()
