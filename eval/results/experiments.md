# Model comparison (Part 7)

Same tasks, same retrieval (contextual + hybrid + rerank), only the model changes. Provider: NVIDIA NIM free trial, so cost is $0; token counts are logged for pricing against a paid deployment.
Built from the held-out runs, see eval/HELDOUT.md.

| Config | Pass rate | Retrieval nDCG@3 | Agent search hit-rate | Avg tokens in/out | Avg cost/task (list price) | Avg latency |
|---|---|---|---|---|---|---|
| Nemotron 3.5 Super VL 120B (NIM) [held-out v1, v5 agent, run 1] + contextual + hybrid + rerank | 89% (25/28) | 0.813 | 96% | 4716 / 653 | $0 (free tier) | 8.1s |
| Nemotron 3.5 Super VL 120B (NIM) [held-out v1, v5 agent, run 2] + contextual + hybrid + rerank | 93% (26/28) | 0.813 | 100% | 4772 / 624 | $0 (free tier) | 7.6s |
| Nemotron 3 Ultra 550B (NIM) [held-out v1, v5 agent] + contextual + hybrid + rerank | 93% (26/28) | 0.813 | 100% | 6341 / 509 | $0 (free tier) | 54.1s |
| Nemotron 3.5 Lightning 30B (NIM) [held-out v1, v5 agent] + contextual + hybrid + rerank | 82% (23/28) | 0.813 | 93% | 6576 / 972 | $0 (free tier) | 11.8s |
| Nemotron 3.5 Super VL 120B (NIM) [held-out v2, v6 agent, run 1] + contextual + hybrid + rerank | 100% (23/23) | 0.779 | 100% | 5275 / 681 | $0 (free tier) | 6.8s |
| Nemotron 3.5 Super VL 120B (NIM) [held-out v2, v6 agent, run 2] + contextual + hybrid + rerank | 100% (23/23) | 0.779 | 100% | 5474 / 686 | $0 (free tier) | 7.7s |
| Nemotron 3.5 Lightning 30B (NIM) [held-out v2, v6 agent] + contextual + hybrid + rerank | 100% (23/23) | 0.779 | 100% | 7613 / 1336 | $0 (free tier) | 17.2s |
| Nemotron 3.5 Super VL 120B (NIM) [held-out v2, v7 agent, run 1 (rescored)] + contextual + hybrid + rerank | 100% (23/23) | 0.779 | 96% | 6394 / 660 | $0 (free tier) | 8.7s |
| Nemotron 3.5 Super VL 120B (NIM) [held-out v2, v7 agent, run 2] + contextual + hybrid + rerank | 100% (23/23) | 0.779 | 100% | 6149 / 636 | $0 (free tier) | 9.6s |
