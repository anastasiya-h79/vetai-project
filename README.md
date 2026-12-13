# VetAI: защищённый помощник по болезням кошек

GraphRAG + агент на LangGraph + разграничение доступа. Работает без внешних AI API.
Это учебный прототип, он не ставит диагнозы и не заменяет врача.

## Что где лежит
| Папка | Содержимое |
|---|---|
| src/ | агент, API и чат, загрузка данных, трейсы и метрики |
| infra/ | docker-compose, Dockerfile, настройки мониторинга |
| docs/ | архитектура и ADR (ADD.md), спецификация, CHANGELOG |
| tests/ | тесты безопасности и тесты промптов (LLM-as-a-Judge) |
| scripts/ | скачивание документов, создание учебного скана |
| data/ | вымышленный внутренний протокол; PDF скачиваются скриптом |

## Запуск на сервере с NVIDIA GPU
    sh scripts/get_data.sh
    docker compose -f infra/docker-compose.full.yml up -d --build
    docker compose -f infra/docker-compose.full.yml exec embeddings ollama pull bge-m3
    docker compose -f infra/docker-compose.full.yml exec app python scripts/make_scan.py
    docker compose -f infra/docker-compose.full.yml exec app python src/ingest.py --limit 6

Чат: http://localhost:8000 (с другого компьютера через SSH-туннель).
Jaeger: 16686, Grafana: 3000, Neo4j: 7474.

## Разработка на Mac
Модели в Ollama (qwen3:8b, bge-m3), базы из infra/docker-compose.yml,
мониторинг из infra/docker-compose.obs.yml.

    uvicorn api:app --app-dir src

## Демо-пользователи (учебные пароли)
| Логин | Пароль | Доступ |
|---|---|---|
| alice | vet123 | врач: все документы |
| bob | breed123 | заводчик: без внутренних протоколов |

## Тесты
    pytest -q          # без модели и баз
    pytest -m live -v  # на запущенной системе

## Ограничения
См. раздел 10 в docs/ADD.md.
