| система                                                           | hit@5     | recall@5  | mrr       | ndcg@5    | задержка, мс | индекс, с |
| ----------------------------------------------------------------- | --------- | --------- | --------- | --------- | ------------ | --------- |
| BM25                                                              | 0.960     | 0.940     | 0.905     | 0.900     | 2            | —         |
| dense · bge-m3                                                    | **1.000** | 0.980     | 0.940     | 0.940     | 218          | 104       |
| hybrid (RRF) · bge-m3                                             | **1.000** | 0.980     | 0.920     | 0.925     | 217          | 104       |
| hybrid + mmarco-mMiniLMv2-L12-H384-v1 · bge-m3                    | **1.000** | 0.980     | 0.940     | 0.946     | 735          | 104       |
| hybrid + bge-reranker-base · bge-m3                               | **1.000** | **1.000** | 0.927     | 0.944     | 1488         | 104       |
| hybrid + gte-multilingual-reranker-base · bge-m3                  | **1.000** | 0.980     | 0.883     | 0.902     | 12427        | 104       |
| hybrid + bge-reranker-v2-m3 · bge-m3                              | **1.000** | 0.980     | **1.000** | **0.985** | 4073         | 104       |
| dense · nomic-embed-text                                          | 0.720     | 0.653     | 0.517     | 0.509     | 65           | 133       |
| hybrid (RRF) · nomic-embed-text                                   | 0.960     | 0.927     | 0.796     | 0.804     | 67           | 133       |
| hybrid + mmarco-mMiniLMv2-L12-H384-v1 · nomic-embed-text          | **1.000** | 0.967     | 0.940     | 0.937     | 611          | 133       |
| hybrid + bge-reranker-base · nomic-embed-text                     | 0.960     | 0.927     | 0.907     | 0.891     | 1233         | 133       |
| hybrid + gte-multilingual-reranker-base · nomic-embed-text        | **1.000** | 0.967     | 0.903     | 0.903     | 11258        | 133       |
| hybrid + bge-reranker-v2-m3 · nomic-embed-text                    | **1.000** | 0.967     | **1.000** | 0.975     | 3691         | 133       |
| dense · snowflake-arctic-embed2                                   | **1.000** | 0.980     | 0.923     | 0.927     | 246          | 115       |
| hybrid (RRF) · snowflake-arctic-embed2                            | **1.000** | 0.980     | 0.880     | 0.896     | 247          | 115       |
| hybrid + mmarco-mMiniLMv2-L12-H384-v1 · snowflake-arctic-embed2   | **1.000** | 0.980     | 0.933     | 0.941     | 780          | 115       |
| hybrid + bge-reranker-base · snowflake-arctic-embed2              | **1.000** | **1.000** | 0.933     | 0.949     | 1518         | 115       |
| hybrid + gte-multilingual-reranker-base · snowflake-arctic-embed2 | **1.000** | 0.980     | 0.913     | 0.924     | 12522        | 115       |
| hybrid + bge-reranker-v2-m3 · snowflake-arctic-embed2             | **1.000** | 0.980     | **1.000** | 0.983     | 4077         | 115       |
