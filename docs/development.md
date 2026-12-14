# Разработка

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

Устройство системы — [architecture.md](architecture.md). Конфигурация, которая замораживается вместе с кодом, лежит в `config.toml`: модели, разбиение, параметры поиска, порог отказа, внешние источники. После freeze её не меняют.

## Внешние источники

Источники перечислены в `config.toml` блоками `[[external.sources]]`; сайт на MediaWiki подключается одним блоком. В режиме `local_plus_external` все включённые источники опрашиваются одновременно с локальным поиском, с общим дедлайном `deadline_s`. Адаптер MediaWiki ищет по ключевым словам из вопроса, соединённым через OR: вопрос целиком поиск MediaWiki почти никогда не находит. Фрагменты сливаются в одну выдачу по скору реранкера. Упавший источник выпадает из выдачи, остальные отвечают. Состояние каждого видно в поле `external_source` ответа и в `/health`.

## Мониторинг

MLflow, Prometheus и Grafana поднимаются в Docker командой `docker compose --profile observability up -d`, сервис и ollama работают на хосте; Prometheus опрашивает сервис по `host.docker.internal:8000`. Адреса — в [README](../README.md#мониторинг-необязательно).

## Презентация

Слайды защиты — Beamer в `docs/presentation/` на теме под шаблон МФТИ. Таблицы результатов и счёт ошибок подставляются из последнего прогона оценки в `reports/`:

```sh
cd docs/presentation && make DEV=/path/to/eval_questions_A.jsonl   # numbers.tex из reports/, диаграмма из docs/c4, PDF через XeLaTeX
```

Нужны TeX Live с XeLaTeX и latexmk, `rsvg-convert` (librsvg) для диаграмм.
