# Retrieval evaluation

32 questions, embedding model `hash`.

| chunk_size | mode | hit@5 | hit@1 | mrr | ndcg@5 |
| --- | --- | --- | --- | --- | --- |
| 150 | keyword | 0.812 | 0.594 | 0.676 | 0.704 |
| 150 | dense | 0.906 | 0.5 | 0.654 | 0.705 |
| 150 | hybrid | 0.844 | 0.531 | 0.66 | 0.7 |
| 700 | keyword | 0.812 | 0.594 | 0.681 | 0.706 |
| 700 | dense | 0.875 | 0.531 | 0.664 | 0.705 |
| 700 | hybrid | 0.875 | 0.594 | 0.708 | 0.749 |

Missed by hybrid search at chunk size 700: How often does Velortin make people feel sick?; Is ibuprofen a problem with Corvantel?; How many Cefavane tablets are allowed in one day?; How much can I spend on lunch for a physician?
