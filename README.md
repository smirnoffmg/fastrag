# fastrag

Прототип для кейса 4 проектного практикума. Сервис отвечает на вопросы по базе документов и ставит ссылки на фрагменты. Если фактов нет, он отказывается отвечать. Википедия служит внешним источником, и при её сбое локальный режим продолжает работать. Устройство системы описано в [docs/architecture.md](docs/architecture.md).

## Что нужно

- [uv](https://docs.astral.sh/uv/) и Python 3.13.
- [ollama](https://ollama.com) с моделью эмбеддингов: `ollama pull bge-m3`.
- Реранкер: `llama-server` из llama.cpp с моделью bge-reranker-v2-m3, эндпоинт `/v1/rerank`.
- LLM за OpenAI-совместимым API (`/chat/completions`). Подойдёт и локальная модель в ollama через `http://localhost:11434/v1`.

## Запуск в Docker

Сервис, MLflow, Prometheus и Grafana поднимаются вместе. ollama и реранкер работают на хосте.

```sh
export DATASET_PATH=/path/to/dataset
docker compose run --rm fastrag index      # индекс в томе fastrag-data
docker compose up -d --build
EVAL_DIR=/path/to/dir-with-dev-set docker compose run --rm fastrag eval --dev /eval/dev.jsonl
```

| Что | Адрес |
| --- | --- |
| API и MCP | <http://localhost:8000>, `/mcp` |
| MLflow | <http://localhost:5001> (порт 5000 на macOS занят) |
| Prometheus | <http://localhost:9090> |
| Grafana | <http://localhost:3000>, вход admin / admin, дашборд «fastrag» |

## Запуск без Docker

```sh
uv sync
cp .env.example .env        # DATASET_PATH и ключи; остальное заморожено в config.toml
set -a; . ./.env; set +a
uv run fastrag index        # индекс в INDEX_DIR, ошибки документов в index/current/errors.json
uv run fastrag serve        # HTTP на :8000, MCP на /mcp
```

Запрос:

```sh
curl -s localhost:8000/ask -H 'content-type: application/json' -d '{"question": "Сколько дней отпуска?"}'
```

| Эндпоинт | Что делает |
| --- | --- |
| `POST /ask` | ответ, ссылки, `refused`, `reason`, состояние внешнего источника |
| `GET /search?q=` | локальные фрагменты со скором реранкера |
| `GET /health` | состояние circuit breaker внешнего источника |
| `GET /ready` | загружен ли индекс |
| `GET /metrics` | метрики Prometheus |
| `/mcp` | те же `ask` и `search` как MCP-инструменты |

## Внешние источники

Источники перечислены в `config.toml` блоками `[[external.sources]]`; сайт на MediaWiki подключается одним блоком. Все включённые источники опрашиваются на каждый вопрос одновременно с локальным поиском, с общим дедлайном `deadline_s`. Фрагменты сливаются в одну выдачу по скору реранкера. Упавший источник выпадает из выдачи, остальные отвечают. Состояние каждого видно в поле `external` ответа и в `/health`.

Wikimedia отвечает 403 автоматическому клиенту без контакта в User-Agent. Контакт команды задаётся в `.env`; без адреса сайта или почты в нём сервис с включёнными внешними источниками не стартует:

```sh
EXTERNAL_USER_AGENT="fastrag/0.1 (https://сайт-или-репозиторий; почта-команды)"
```

## Dataset B

После freeze меняется только окружение:

```sh
DATASET_PATH=/path/to/dataset-b INDEX_DIR=index-b uv run fastrag index
INDEX_DIR=index-b uv run fastrag serve
```

Если папки `DATASET_PATH` нет или в ней не нашлось ни одного документа, индексация завершается с кодом 1 и рабочий индекс не трогает.

## Оценка

```sh
uv run fastrag eval --dev dev.jsonl            # поиск и ответы, без судьи
uv run fastrag eval --dev dev.jsonl --judge    # плюс LLM-судья (по умолчанию модель из config.toml)
uv run fastrag eval --dev dev.jsonl --judge qwen2.5:7b --repeats 3
uv run fastrag eval --dev dev.jsonl --retrieval-only
```

Формат dev-набора — JSON Lines, поля `answer` и `paraphrases` необязательны. Набор читается строго: повтор `id` или поле не того типа (строка вместо списка, `"false"` вместо `false`) останавливают прогон с номером строки:

```json
{"id": "q1", "question": "Сколько дней отпуска?", "relevant_docs": ["vacation.md"], "answerable": true,
 "answer": "28 календарных дней", "paraphrases": ["Какова продолжительность отпуска?"]}
```

Сравниваются три системы: `baseline` (BM25 сразу в ту же модель, без гейта), `final` и `final_no_external` (без внешних источников). Что считается:

| Группа | Метрики | Нужен судья |
| --- | --- | --- |
| Поиск | recall@k, MRR, nDCG@k для BM25 и гибрида с реранкером | нет |
| Верность ответа | `token_f1` против эталона; `judge_correct` | только для второй |
| Ссылки на документы | `cited_doc_precision`, `cited_doc_recall` против `relevant_docs` | нет |
| Утверждения | `citation_recall`, `citation_precision`, `unsupported_share`; `uncited_share` — доля предложений без ссылки | кроме `uncited_share` |
| Отказы | `refusal_precision`, `refusal_recall`, `false_refusal_rate`, `answered_unanswerable_rate` | нет |
| Устойчивость | `repeat_agreement`, `paraphrase_agreement`: то же решение с теми же документами; при `--repeats 1` повтор не проверяется | нет |
| Сбои модели | `model_unavailable` — число вопросов, на которые модель не ответила; они не входят ни в одну метрику выше | нет |

Результат в `reports/`: `eval.md` (таблицы и ошибки по категориям), `retrieval.json`, `answers.json`, `errors.jsonl` (каждый ошибочный случай целиком, для разбора). Если задан `MLFLOW_TRACKING_URI`, прогон с метриками и артефактами записывается в MLflow. Вердикты судьи перед защитой проверяют выборочно вручную.

## Презентация

Слайды защиты — Beamer в `docs/presentation/` на теме под шаблон МФТИ. Таблицы результатов и счёт ошибок подставляются из последнего прогона оценки в `reports/`:

```sh
cd docs/presentation
make DEV=/path/to/dev.jsonl              # numbers.tex из reports/, диаграмма из docs/c4, PDF через XeLaTeX
make REPORTS=../../reports DEV=/path/to/dev.jsonl
```

Нужны TeX Live с XeLaTeX и latexmk, `rsvg-convert` (librsvg) для диаграмм.

## Разработка

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```
