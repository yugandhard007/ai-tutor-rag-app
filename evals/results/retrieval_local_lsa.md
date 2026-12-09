# Retrieval eval: `local:lsa`

57 labelled questions, top-6 passages, page-level match.

| mode | hit@1 | hit@3 | hit@6 | mrr | p50 latency |
|---|---|---|---|---|---|
| bm25 | 0.58 | 0.86 | 0.91 | 0.72 | 30.2 ms |
| dense | 0.49 | 0.58 | 0.74 | 0.56 | 9.9 ms |
| hybrid | 0.53 | 0.82 | 0.91 | 0.69 | 40.7 ms |

Hit@6 by question type (multi-source: share of parts found):

| mode | howto (n=13) | identifier (n=20) | multi (n=4) | paraphrase (n=20) |
|---|---|---|---|---|
| bm25 | 1.00 | 0.95 | 0.38 | 0.85 |
| dense | 0.77 | 0.70 | 0.38 | 0.75 |
| hybrid | 0.85 | 1.00 | 0.50 | 0.90 |

Hybrid misses at 6: q10, q20, q49, q53, q56
