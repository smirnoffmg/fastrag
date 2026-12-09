# Оценка fastrag

## Поиск

| система         | hit@5 | recall@5 | mrr   | ndcg@5 |
| --------------- | ----- | -------- | ----- | ------ |
| bm25 (baseline) | 0.960 | 0.940    | 0.905 | 0.900  |
| hybrid + rerank | 1.000 | 0.980    | 1.000 | 0.985  |

## Ответы

| система           | judge_correct | token_f1 | cited_doc_precision | cited_doc_recall | citation_recall | citation_precision | unsupported_share | uncited_share | refusal_precision | refusal_recall | false_refusal_rate | answered_unanswerable_rate | repeat_agreement | model_unavailable |
| ----------------- | ------------- | -------- | ------------------- | ---------------- | --------------- | ------------------ | ----------------- | ------------- | ----------------- | -------------- | ------------------ | -------------------------- | ---------------- | ----------------- |
| baseline          | 0.900         | 0.469    | 0.892               | 0.933            | 0.782           | 0.749              | 0.218             | 0.138         | 0.444             | 0.800          | 0.200              | 0.200                      | —                | 0                 |
| final             | 0.905         | 0.461    | 0.881               | 0.937            | 0.781           | 0.890              | 0.219             | 0.130         | 0.556             | 1.000          | 0.160              | 0.000                      | 1.000            | 0                 |
| final_no_external | 0.947         | 0.476    | 0.947               | 0.982            | 0.822           | 0.914              | 0.178             | 0.101         | 0.455             | 1.000          | 0.240              | 0.000                      | —                | 0                 |

Вердикты LLM-судьи перед защитой выборочно проверить вручную.

## Ошибки по категориям

### baseline

| категория             | случаев |
| --------------------- | ------- |
| unsupported_claims    | 8       |
| uncited_claims        | 7       |
| false_refusal         | 5       |
| incorrect             | 2       |
| answered_unanswerable | 1       |
| retrieval_miss        | 1       |

### final

| категория          | случаев |
| ------------------ | ------- |
| unsupported_claims | 10      |
| uncited_claims     | 7       |
| false_refusal      | 4       |
| incorrect          | 2       |
| wrong_source       | 1       |

### final_no_external

| категория          | случаев |
| ------------------ | ------- |
| unsupported_claims | 8       |
| false_refusal      | 6       |
| uncited_claims     | 5       |
| incorrect          | 1       |

Случаи целиком — в `errors.jsonl`; из них выбирают 5–10 для разбора.
