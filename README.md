# fastrag

Прототип для кейса 4 проектного практикума. Сервис отвечает на вопросы по базе документов и ставит ссылки на фрагменты. Если фактов нет, он отказывается отвечать. Википедия служит внешним источником, и при её сбое локальный режим продолжает работать. Устройство системы описано в [docs/architecture.md](docs/architecture.md).

## Что нужно

- [uv](https://docs.astral.sh/uv/) и Python 3.13.
- Конечная точка с OpenAI-совместимым API: `/chat/completions` для генерации и `/embeddings` для эмбеддингов (`LLM_BASE_URL`, `LLM_API_KEY`). Подойдут ollama, vLLM или шлюз организатора. Код и промпты от модели не зависят. Генеративную модель задаёт `LLM_MODEL`, модель эмбеддингов (`bge-m3`) названа в `config.toml` и должна быть доступна на этой же точке.
- Интернет при первом запуске: веса реранкера bge-reranker-v2-m3 (около 2,3 ГБ) скачиваются с Hugging Face по закреплённой ревизии из `config.toml` и считаются на CPU внутри сервиса. Каталог весов задаёт `MODELS_DIR`; без него используется `~/.cache/huggingface`. На закрытом стенде веса можно положить в `MODELS_DIR` заранее.
- Минимум ресурсов: 4 ядра CPU и 8 ГБ памяти, GPU не нужен.

## Запуск по шагам

1. Зависимости: `uv sync`.
2. Модели в ollama, если своей конечной точки нет: [ollama](https://ollama.com), затем `ollama pull qwen2.5:7b` (генерация) и `ollama pull bge-m3` (эмбеддинги). Сервис ollama слушает `http://localhost:11434`.
3. Веса реранкера заранее (около 2,3 ГБ, один раз; в холодный старт они не входят) и проверка эмбеддингов: `uv run fastrag models`. Команде нужны переменные из шага 4, а при заданном `MODELS_DIR` он тоже.
4. Окружение: `cp .env.example .env`, в нём указать `DATA_DIR` (каталог с `.docx`) и подключение к LLM (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`; для ollama из шага 2 ключ пустой, остальное как в примере).
5. Старт: `set -a; . ./.env; set +a; uv run fastrag serve`. Готовность: `curl -s localhost:8000/health` отвечает 200.
6. Индексация: `curl -s -X POST localhost:8000/index`. Тело `{"data_dir": "/путь"}` необязательно, без него берётся `DATA_DIR`. Для закрытого корпуса укажите его путь здесь или в `DATA_DIR`.
7. Вопрос: пример ниже. Интерфейс Swagger с теми же запросами открывается на <http://localhost:8000/docs>.

`uv run fastrag index` строит тот же индекс из командной строки. Запрос:

```sh
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Сколько дней отпуска?", "mode": "local_plus_external", "top_k": 5}'
```

| Эндпоинт         | Что делает                                                                                                                                              |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /health`    | `status`, `index_ready`, `documents_indexed`, `external_enabled` и состояние circuit breaker внешних источников                                         |
| `POST /index`    | синхронная полная переиндексация; ответ `documents_indexed`, `chunks_indexed`, `elapsed_sec`, `documents_failed`, `errors_report`; при ошибке 400 и `error_message`, рабочий индекс остаётся |
| `POST /ask`      | `mode` (`local_only` по умолчанию или `local_plus_external`), `top_k` (5); ответ `status`, `answer`, `sources`, `retrieved`, `external_source`          |
| `GET /search?q=` | локальные фрагменты со скором реранкера                                                                                                                 |
| `GET /metrics`   | метрики Prometheus                                                                                                                                      |
| `/mcp`           | `ask` и `search` как MCP-инструменты                                                                                                                    |

Статусы `/ask`: `answered` (источники в `sources`), `insufficient_evidence` (фактов не хватает, HTTP 200), `error` (сбой модели, HTTP 503). Список `retrieved` приходит всегда, в том числе при отказе: по нему считают HitRate@5. `doc_id` равен имени файла без расширения. `external_source.status`: `ok`, `disabled`, `unavailable`, `timeout`, `error`; при сбое внешнего источника ответ остаётся HTTP 200 с локальным результатом.

## Переменные окружения

| Переменная                                 | Назначение                                                                                     |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| `DATA_DIR`                                 | каталог с документами; `POST /index` без тела берёт его                                        |
| `INDEX_DIR`                                | каталог индекса (чистый на финальной проверке)                                                 |
| `PORT`                                     | порт HTTP, по умолчанию 8000                                                                   |
| `EXTERNAL_ENABLED`                         | `true` или `false`, глобальный переключатель внешних источников                                |
| `EXTERNAL_BASE_URL`                        | адрес API внешних источников; заменяет адрес каждого источника из `config.toml`                |
| `EXTERNAL_TIMEOUT_SEC`                     | общий дедлайн внешнего поиска; источник, которому повторы не помещаются в него, теряет повторы |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | подключение к генерации и к эмбеддингам, модель генерации |
| `MODELS_DIR` | каталог весов реранкера |

## Запуск в Docker

Необязателен. Сервис, MLflow, Prometheus и Grafana поднимаются вместе; ollama работает вне Compose.

```sh
export DATA_DIR=/path/to/dataset
docker compose up -d --build
curl -s -X POST localhost:8000/index
EVAL_DIR=/path/to/dir-with-dev-set docker compose run --rm fastrag eval --dev /eval/dev.jsonl
```

| Что        | Адрес                                                          |
| ---------- | -------------------------------------------------------------- |
| API и MCP  | <http://localhost:8000>, `/mcp`                                |
| MLflow     | <http://localhost:5001> (порт 5000 на macOS занят)             |
| Prometheus | <http://localhost:9090>                                        |
| Grafana    | <http://localhost:3000>, вход admin / admin, дашборд «fastrag» |

## Внешние источники

Источники перечислены в `config.toml` блоками `[[external.sources]]`; сайт на MediaWiki подключается одним блоком. Все включённые источники опрашиваются на каждый вопрос одновременно с локальным поиском, с общим дедлайном `deadline_s`. Фрагменты сливаются в одну выдачу по скору реранкера. Упавший источник выпадает из выдачи, остальные отвечают. Состояние каждого видно в поле `external` ответа и в `/health`. Адаптер MediaWiki ищет по ключевым словам из вопроса, соединённым через OR, а не по всей формулировке.

Wikimedia отвечает 403 автоматическому клиенту без контакта в User-Agent. Контакт команды задаётся в `.env`; без адреса сайта или почты в нём сервис стартует с предупреждением в журнале, а Википедия, скорее всего, ответит 403 и будет считаться недоступной:

```sh
EXTERNAL_USER_AGENT="fastrag/0.1 (https://сайт-или-репозиторий; почта-команды)"
```

## Dataset B

После freeze меняется только окружение. Ни код, ни промпты, ни `config.toml` не трогают:

```sh
DATA_DIR=/path/to/dataset-b/documents INDEX_DIR=index-b uv run fastrag serve
curl -s -X POST localhost:8000/index          # documents_indexed должен быть 30
```

Если каталога нет или в нём не нашлось ни одного документа, индексация отвечает 400, а рабочий индекс остаётся. Файл, который не удалось прочитать, не останавливает прогон: он попадает в `$INDEX_DIR/current/errors.json`. Число таких файлов приходит в ответе `/index` как `documents_failed`, путь к журналу как `errors_report`. Два файла с одинаковым именем в разных папках дают один `doc_id`, второй пропускается и попадает в тот же журнал.

## Оценка

```sh
uv run fastrag eval --dev dev.jsonl            # поиск и ответы, без судьи
uv run fastrag eval --dev dev.jsonl --judge    # плюс LLM-судья (по умолчанию модель из config.toml)
uv run fastrag eval --dev dev.jsonl --judge qwen2.5:7b --repeats 3
uv run fastrag eval --dev dev.jsonl --retrieval-only
```

Формат dev-набора — JSON Lines, поля `answer` и `paraphrases` необязательны. Файл контрольных вопросов контракта (`eval_questions_A.jsonl`) читается как есть: `expected_doc_ids`, `expected_status` и `reference_answer` соответствуют `relevant_docs`, `answerable` и `answer`. Набор читается строго: повтор `id` или поле не того типа (строка вместо списка, `"false"` вместо `false`) останавливают прогон с номером строки:

```json
{"id": "q1", "question": "Сколько дней отпуска?", "relevant_docs": ["vacation.md"], "answerable": true,
 "answer": "28 календарных дней", "paraphrases": ["Какова продолжительность отпуска?"]}
```

Сравниваются три системы: `baseline` (BM25 сразу в ту же модель, без гейта), `final` и `final_no_external` (без внешних источников). Что считается:

| Группа              | Метрики                                                                                                                  | Нужен судья           |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------ | --------------------- |
| Поиск               | recall@k, MRR, nDCG@k для BM25 и гибрида с реранкером                                                                    | нет                   |
| Верность ответа     | `token_f1` против эталона; `judge_correct`                                                                               | только для второй     |
| Ссылки на документы | `cited_doc_precision`, `cited_doc_recall` против `relevant_docs`                                                         | нет                   |
| Утверждения         | `citation_recall`, `citation_precision`, `unsupported_share`; `uncited_share` — доля предложений без ссылки              | кроме `uncited_share` |
| Отказы              | `refusal_precision`, `refusal_recall`, `false_refusal_rate`, `answered_unanswerable_rate`                                | нет                   |
| Устойчивость        | `repeat_agreement`, `paraphrase_agreement`: то же решение с теми же документами; при `--repeats 1` повтор не проверяется | нет                   |
| Сбои модели         | `model_unavailable` — число вопросов, на которые модель не ответила; они не входят ни в одну метрику выше                | нет                   |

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
