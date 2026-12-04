# Regression log

One row per full-suite run (`uv run python -m eval.harness --log "what changed"`).
Each fix is followed by a re-run of the **whole** task set, so anything it broke elsewhere shows up.

| Date | Version / change | Config | Pass rate | nDCG@3 | Notes |
|---|---|---|---|---|---|
| 2026-12-04 14:45 | v1: baseline | Nemotron 3 Ultra 550B (NIM) + contextual + hybrid + rerank | 89% (16/18) | 0.973 | failures — reasoning: T01; retrieval: T10 |
| 2026-12-04 14:57 | v2: system prompt: act in the same turn when explicitly asked (fixes announce-but-don't-act) | Nemotron 3 Ultra 550B (NIM) + contextual + hybrid + rerank | 89% (16/18) | 0.973 | failures — reasoning: T01; retrieval: T10 |
| 2026-12-04 15:07 | v3: search_policy returns top-5 chunks instead of 3 (retrieval fix for exception rules) | Nemotron 3 Ultra 550B (NIM) + contextual + hybrid + rerank | 100% (18/18) | 0.973 | failures — none |
| 2026-12-04 15:19 | v4: prompt: put deciding facts (closure, hours, children) in search queries + harness fix: unicode-safe reply matching | Nemotron 3 Ultra 550B (NIM) + contextual + hybrid + rerank | 94% (17/18) | 0.973 | failures — retrieval: T10 |
| 2026-12-04 15:37 | v5: policy docs: group & loyalty rules now cross-reference the year-end blackout (self-contained chunks) | Nemotron 3 Ultra 550B (NIM) + contextual + hybrid + rerank | 100% (18/18) | 0.977 | failures — none |
| 2026-12-04 15:40 | v5 on Nemotron 3.5 Super (new default agent; Ultra NIM trial slowed to ~39s/task) | Nemotron 3.5 Super VL 120B (NIM) + contextual + hybrid + rerank | 100% (18/18) | 0.977 | failures — none |
