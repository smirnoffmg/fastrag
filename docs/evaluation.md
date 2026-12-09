# Оценка

Скрипт оценки прогоняет dev-набор через то же ядро, что и `POST /ask`, и сравнивает три системы: `baseline` (BM25 сразу в ту же модель, без гейта), `final` и `final_no_external` (без внешних источников). `final` обращается к внешним источникам только для вопросов с `mode: local_plus_external`, как это делает эксперт через `/ask`.

```sh
make eval DEV=/path/to/eval_questions_A.jsonl   # в Docker, с судьёй
uv run fastrag eval --dev dev.jsonl             # поиск и ответы, без судьи
uv run fastrag eval --dev dev.jsonl --judge     # плюс LLM-судья (по умолчанию модель из config.toml)
uv run fastrag eval --dev dev.jsonl --judge qwen2.5:7b --repeats 3
uv run fastrag eval --dev dev.jsonl --retrieval-only
```

Последний прогон и его разбор: [reports/eval.md](../reports/eval.md), [reports/error-analysis.md](../reports/error-analysis.md), подбор порога отказа — [reports/gate.md](../reports/gate.md), сравнение эмбеддеров и реранкеров — [reports/compare.md](../reports/compare.md) (`uv run fastrag compare`, матрица в `compare.toml`).

## Формат dev-набора

JSON Lines. Файл контрольных вопросов организаторов (`eval_questions_A.jsonl`) читается как есть: `expected_doc_ids`, `expected_status` и `reference_answer` соответствуют `relevant_docs`, `answerable` и `answer`, `mode` задаёт режим вопроса. Собственный формат команды — с полями `answer` и `paraphrases` (необязательны), без `mode` вопрос задаётся с внешними источниками. Набор читается строго: повтор `id`, неизвестный `mode` или поле не того типа (строка вместо списка, `"false"` вместо `false`) останавливают прогон с номером строки:

```json
{"id": "q1", "question": "Сколько дней отпуска?", "relevant_docs": ["vacation.md"], "answerable": true,
 "answer": "28 календарных дней", "paraphrases": ["Какова продолжительность отпуска?"]}
```

## Метрики

| Группа              | Метрики                                                                                                                  | Нужен судья           |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------ | --------------------- |
| Поиск               | hit@k, recall@k, MRR, nDCG@k для BM25 и гибрида с реранкером                                                             | нет                   |
| Верность ответа     | `token_f1` против эталона; `judge_correct`                                                                               | только для второй     |
| Ссылки на документы | `cited_doc_precision`, `cited_doc_recall` против `relevant_docs`                                                         | нет                   |
| Утверждения         | `citation_recall`, `citation_precision`, `unsupported_share`; `uncited_share` — доля предложений без ссылки              | кроме `uncited_share` |
| Отказы              | `refusal_precision`, `refusal_recall`, `false_refusal_rate`, `answered_unanswerable_rate`                                | нет                   |
| Устойчивость        | `repeat_agreement`, `paraphrase_agreement`: то же решение с теми же документами; при `--repeats 1` повтор не проверяется | нет                   |
| Сбои модели         | `model_unavailable` — число вопросов, на которые модель не ответила; они не входят ни в одну метрику выше                | нет                   |

Результат в `reports/`: `eval.md` (таблицы и ошибки по категориям), `retrieval.json`, `answers.json`, `errors.jsonl` (каждый ошибочный случай целиком, для разбора). Если задан `MLFLOW_TRACKING_URI`, прогон с метриками и артефактами записывается в MLflow. Судья по умолчанию — та же модель, что генерирует ответы, поэтому его вердикты перед защитой проверяют выборочно вручную.
