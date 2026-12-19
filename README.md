# fastrag

Прототип для кейса 4 проектного практикума. Сервис отвечает на вопросы по базе документов и ставит ссылки на фрагменты. Если фактов нет, он отказывается отвечать. Википедия служит внешним источником, и при её сбое локальный режим продолжает работать. Устройство системы описано в [docs/architecture.md](docs/architecture.md), оценка - в [docs/evaluation.md](docs/evaluation.md), разработка - в [docs/development.md](docs/development.md).

![Ответ на вопрос о днях выплаты зарплаты: номер ссылки подсвечивает фрагмент регламента, на который она опирается](docs/screenshots/answer.png)

Веб-интерфейс открывается на <http://localhost:8000/> после запуска. Номер в ответе ведёт к фрагменту документа; переключатель "Искать " в Википедии» добавляет внешний источник.

![Ответ с источником из Википедии: статья UDP рядом с инструкцией по PhonerLite](docs/screenshots/wikipedia.png)

## Что нужно

- [uv](https://docs.astral.sh/uv/) и Python 3.13.
- Конечная точка с OpenAI-совместимым API: `/chat/completions` для генерации и `/embeddings` для эмбеддингов (`LLM_BASE_URL`, `LLM_API_KEY`). Подойдут ollama, vLLM или шлюз организатора. Код и промпты от модели не зависят. Генеративную модель задаёт `LLM_MODEL`, модель эмбеддингов (`bge-m3`) названа в `config.toml` и должна быть доступна на этой же точке.
- Интернет при первом запуске: веса реранкера bge-reranker-v2-m3 (около 2,3 ГБ) скачиваются с Hugging Face по закреплённой ревизии из `config.toml` и считаются на CPU внутри сервиса. Каталог весов задаёт `MODELS_DIR`; без него используется `~/.cache/huggingface`. На закрытом стенде веса можно положить в `MODELS_DIR` заранее.
- Минимум ресурсов: 4 ядра CPU и 8 ГБ памяти, GPU не нужен.

## Запуск по шагам

1. Зависимости: `uv sync`.
2. Модели в ollama, если своей конечной точки нет: установить [ollama](https://ollama.com), затем `ollama pull qwen2.5:7b` (генерация) и `ollama pull bge-m3` (эмбеддинги). Сервис ollama слушает `http://localhost:11434`.
3. Окружение: `cp .env.example .env`, в нём указать `DATA_DIR` (каталог датасета: его корень или папку `documents/` внутри) и подключение к LLM (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`; для ollama из шага 2 ключ пустой, остальное как в примере). Сервис сам `.env` не читает, его передаёт `uv run --env-file .env`; цели Makefile делают это сами.
4. Веса реранкера заранее (около 2,3 ГБ, один раз; иначе они скачиваются при старте) и проверка эмбеддингов: `make models`. `MODELS_DIR` у команды тот же, что и у сервиса.
5. Старт: `make serve`. Готовность: `make health` (`curl -s localhost:8000/health`) отвечает 200.
6. Индексация: `make index` (`curl -s -X POST localhost:8000/index`). Тело `{"data_dir": "/путь"}` необязательно, без него берётся `DATA_DIR`.
7. Вопрос: пример ниже. Swagger с теми же запросами открывается на <http://localhost:8000/docs>, простой веб-интерфейс - на <http://localhost:8000/>.

```sh
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Сколько дней отпуска?", "mode": "local_plus_external", "top_k": 5}'
```

`uv run fastrag index` строит тот же индекс из командной строки.

| Эндпоинт         | Что делает                                                                                                                                                                                   |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /health`    | `status`, `index_ready`, `documents_indexed`, `external_enabled`, состояние circuit breaker внешних источников и `refusal_threshold` (порог отказа на оценке реранкера)                      |
| `POST /index`    | синхронная полная переиндексация; ответ `documents_indexed`, `chunks_indexed`, `elapsed_sec`, `documents_failed`, `errors_report`; при ошибке 400 и `error_message`, рабочий индекс остаётся |
| `POST /ask`      | `mode` (`local_only` по умолчанию или `local_plus_external`), `top_k` (5); ответ `status`, `answer`, `sources`, `retrieved`, `external_source`                                               |
| `GET /search?q=` | локальные фрагменты со скором реранкера                                                                                                                                                      |
| `GET /metrics`   | метрики Prometheus                                                                                                                                                                           |
| `/mcp`           | `ask` и `search` как MCP-инструменты                                                                                                                                                         |

Статусы `/ask`: `answered` (источники в `sources`), `insufficient_evidence` (фактов не хватает, HTTP 200), `error` (сбой модели или ответ не уложился в `deadline_s` из `config.toml`, 55 с; HTTP 503). Список `retrieved` приходит всегда, в том числе при отказе: по нему считают HitRate@5. `doc_id` равен имени файла без расширения. `external_source.status`: `ok`, `disabled`, `unavailable`, `timeout`, `error`; при сбое внешнего источника ответ остаётся HTTP 200 с локальным результатом.

## Переменные окружения

| Переменная                                 | Назначение                                                                                                                   |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| `DATA_DIR`                                 | каталог датасета (корень с `documents/` или сама папка с документами); `POST /index` без тела берёт его                      |
| `INDEX_DIR`                                | каталог индекса, по умолчанию `index`                                                                                        |
| `PORT`                                     | порт HTTP, по умолчанию 8000                                                                                                 |
| `EXTERNAL_ENABLED`                         | `true`/`false` (также `1`/`0`, `yes`/`no`, `on`/`off`), глобальный переключатель внешних источников                          |
| `EXTERNAL_BASE_URL`                        | полный адрес API MediaWiki, например `https://ru.wikipedia.org/w/api.php`; заменяет адрес каждого источника из `config.toml` |
| `EXTERNAL_TIMEOUT_SEC`                     | общий дедлайн внешнего поиска; источник, которому повторы не помещаются в него, теряет повторы                               |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | подключение к генерации и к эмбеддингам, модель генерации                                                                    |
| `MODELS_DIR`                               | каталог весов реранкера                                                                                                      |
| `EXTERNAL_USER_AGENT`                      | необязательно; User-Agent запросов к внешним источникам                                                                      |

## Внешние источники

Список фиксирован в `config.toml` блоками `[[external.sources]]`. Сейчас это один источник - русская Википедия (`https://ru.wikipedia.org/w/api.php`). В режиме `local_plus_external` он опрашивается одновременно с локальным поиском, с общим дедлайном; его фрагменты сливаются с локальными по скору реранкера. Если источник выключен или недоступен, ответ строится по локальной базе.

Wikimedia отвечает 403 автоматическому клиенту без контакта в User-Agent. По умолчанию сервис представляется как `fastrag/0.1 (https://github.com/smirnoffmg/fastrag)`; `EXTERNAL_USER_AGENT` нужен, только чтобы указать другой контакт.

## Dataset B

После freeze меняется только окружение. Ни код, ни промпты, ни `config.toml` не трогают:

```sh
DATA_DIR=/path/to/Dataset_B INDEX_DIR=index-b uv run fastrag serve
curl -s -X POST localhost:8000/index          # documents_indexed должен быть 30
```

Если в каталоге есть папка `documents/`, индексируется только она: `README.md` и `manifest.jsonl` датасета документами не считаются. Если каталога нет или в нём не нашлось ни одного документа, индексация отвечает 400, а рабочий индекс остаётся. Файл, который не удалось прочитать, не останавливает прогон: он попадает в `$INDEX_DIR/current/errors.json`. Число таких файлов приходит в ответе `/index` как `documents_failed`, путь к журналу как `errors_report`.

## Мониторинг (необязательно)

MLflow, Prometheus и Grafana поднимаются в Docker, сервис работает на хосте:

```sh
docker compose --profile observability up -d
```

| Что        | Адрес                                                          |
| ---------- | -------------------------------------------------------------- |
| MLflow     | <http://localhost:5001>                                        |
| Prometheus | <http://localhost:9090>                                        |
| Grafana    | <http://localhost:3000>, вход admin / admin, дашборд "fastrag" |

Чтобы прогоны оценки попадали в MLflow, задайте `MLFLOW_TRACKING_URI=http://localhost:5001`.
