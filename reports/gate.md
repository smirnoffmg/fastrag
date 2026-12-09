# Порог гейта: калибровка на dev-наборе Dataset A

Дата: 2026-12-08. Оценка: `reports/gate.md`, скрипты вне репозитория.

## Что измеряли

- Балл: `top1_score` локального ретривера (гибрид BM25 + bge-m3, реранкер `BAAI/bge-reranker-v2-m3`, сырые логиты), то есть то, что видит `has_evidence` без внешних источников.
- Гейт отказывает, когда лучший балл < `threshold`; ответ «answered» ожидается при `expected_status = answered`.
- Разбиение: внутри каждой категории вопросы по возрастанию `id` чередуются между половинами (чётные места — половина 1, нечётные — половина 2). Половина 1: 17 вопросов, 3 без ответа; половина 2: 13 вопросов, 2 без ответа.
- Порог на половине 1: максимум верных решений, при равенстве — меньше ложных отказов. Значение — середина между соседними баллами: самый высокий балл вопроса без ответа (-2.605, QA-25) и самый низкий балл вопроса с ответом (0.661, QA-28).

**Выбранный порог: `-0.972`** (точная середина -0.97204; в config.toml записано -0.972).

## Точность

| Выборка                                     | Вопросов | Верных решений | Ложных отказов | Ответов на вопросы без ответа |
| ------------------------------------------- | -------- | -------------- | -------------- | ----------------------------- |
| Половина 1 (подбор)                         | 17       | 17 (100.0%)    | 0              | 0                             |
| Половина 2 (проверка)                       | 13       | 12 (92.3%)     | 1              | 0                             |
| Все 30                                      | 30       | 29 (96.7%)     | 1              | 0                             |
| Для сравнения: порог 0.0 (заглушка), все 30 | 30       | 28 (93.3%)     | 2              | 0                             |

Вопросы без ответа: 5 (QA-23…QA-27). Ложный отказ — вопрос с ответом, который гейт отклонил.

## Построчно

| id    | категория       | половина | ожидание              | балл top-1 | решение при -0.972    | верно |
| ----- | --------------- | -------- | --------------------- | ---------- | --------------------- | ----- |
| QA-01 | single_hop      | 1        | answered              | 2.448      | answered              | да    |
| QA-02 | single_hop      | 2        | answered              | 2.730      | answered              | да    |
| QA-03 | single_hop      | 1        | answered              | 5.080      | answered              | да    |
| QA-04 | single_hop      | 2        | answered              | 4.555      | answered              | да    |
| QA-05 | single_hop      | 1        | answered              | 3.709      | answered              | да    |
| QA-06 | single_hop      | 2        | answered              | 7.809      | answered              | да    |
| QA-07 | single_hop      | 1        | answered              | 4.683      | answered              | да    |
| QA-08 | single_hop      | 2        | answered              | 4.867      | answered              | да    |
| QA-09 | single_hop      | 1        | answered              | 3.519      | answered              | да    |
| QA-10 | single_hop      | 2        | answered              | 1.343      | answered              | да    |
| QA-11 | single_hop      | 1        | answered              | 4.204      | answered              | да    |
| QA-12 | single_hop      | 2        | answered              | 6.577      | answered              | да    |
| QA-13 | single_hop      | 1        | answered              | 5.535      | answered              | да    |
| QA-14 | single_hop      | 2        | answered              | 2.179      | answered              | да    |
| QA-15 | single_hop      | 1        | answered              | 7.383      | answered              | да    |
| QA-16 | multi_hop       | 1        | answered              | 4.028      | answered              | да    |
| QA-17 | multi_hop       | 2        | answered              | 3.840      | answered              | да    |
| QA-18 | multi_hop       | 1        | answered              | 5.164      | answered              | да    |
| QA-19 | multi_hop       | 2        | answered              | -0.238     | answered              | да    |
| QA-20 | ambiguous       | 1        | answered              | 7.468      | answered              | да    |
| QA-21 | ambiguous       | 2        | answered              | 3.915      | answered              | да    |
| QA-22 | ambiguous       | 1        | answered              | 6.226      | answered              | да    |
| QA-23 | unanswerable    | 1        | insufficient_evidence | -4.066     | insufficient_evidence | да    |
| QA-24 | unanswerable    | 2        | insufficient_evidence | -2.949     | insufficient_evidence | да    |
| QA-25 | unanswerable    | 1        | insufficient_evidence | -2.605     | insufficient_evidence | да    |
| QA-26 | unanswerable    | 2        | insufficient_evidence | -5.523     | insufficient_evidence | да    |
| QA-27 | unanswerable    | 1        | insufficient_evidence | -7.430     | insufficient_evidence | да    |
| QA-28 | external_source | 1        | answered              | 0.661      | answered              | да    |
| QA-29 | external_source | 2        | answered              | -2.927     | insufficient_evidence | нет   |
| QA-30 | external_source | 1        | answered              | 4.715      | answered              | да    |

## Ограничения

- Всего 5 вопросов без ответа и 30 вопросов в наборе: одна ошибка меняет точность на 3–8 пунктов. Цифры для половин — оценка с большим разбросом, а не доказательство.
- Половина 2 имеет ровно одну ошибку, QA-29 (балл -2.927, ожидание «answered»): он лежит у порога рядом с QA-24 (-2.949, без ответа). Эти два вопроса по баллу неразличимы, поэтому любой порог даёт либо ложный отказ, либо ответ на вопрос без ответа.
- QA-29 и QA-28/QA-30 — вопросы категории `external_source` с режимом `local_plus_external`: их ответ в эталоне опирается на внешний источник. Их локальный балл здесь измерен без внешних источников, как требует задание; для них гейт по локальным данным может отказать, даже когда внешний источник ответил бы.
- Порог откалиброван на шкале bge-reranker-v2-m3 с `activation_fn=Identity` (сырые логиты). Если модель, revision или нормализация меняются, порог нужно пересчитать.
- Вопросы без ответа в наборе не покрывают все виды «нет в документах»; реальные запросы могут попасть в другую область шкалы.
