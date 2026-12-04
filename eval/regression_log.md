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
| 2026-12-04 16:27 | v5 frozen, first held-out run [HELDOUT] | Nemotron 3.5 Super VL 120B (NIM) + contextual + hybrid + rerank | 89% (25/28) | 0.813 | failures — reasoning: H04, H05, H15 |
| 2026-12-04 17:33 | v6: refused refund no longer blocks a requested cancellation (prompt); change_departure_date removes discounts in the peak period and enforces the 90-day limit (code); +T19-T22 for these classes; harness: network errors abort instead of failing tasks, said-vs-did flag | Nemotron 3.5 Super VL 120B (NIM) + contextual + hybrid + rerank | 100% (22/22) | 0.930 | failures — none |
| 2026-12-04 17:15 | v5 repeat run on held-out v1 (run-to-run variance check) [HELDOUT] | Nemotron 3.5 Super VL 120B (NIM) + contextual + hybrid + rerank | 93% (26/28) | 0.813 | failures — reasoning: H04, H05 |
| 2026-12-04 17:26 | v5, model comparison: Nemotron 3.5 Lightning on held-out v1 (5 tasks re-run after a local DNS outage) [HELDOUT] | Nemotron 3.5 Lightning 30B (NIM) + contextual + hybrid + rerank | 82% (23/28) | 0.813 | failures — reasoning: H01, H04, H05, H15; retrieval: H13 |
| 2026-12-04 17:47 | v5, model comparison: Nemotron 3 Ultra on held-out v1 (23 tasks re-run after a local DNS outage) [HELDOUT] | Nemotron 3 Ultra 550B (NIM) + contextual + hybrid + rerank | 93% (26/28) | 0.813 | failures — reasoning: H04, H15 |
| 2026-12-04 17:40 | v6 frozen; first run on fresh held-out v2 (written after the v6 fixes) [HELDOUT-V2] | Nemotron 3.5 Super VL 120B (NIM) + contextual + hybrid + rerank | 100% (23/23) | 0.779 | failures — none |
| 2026-12-04 17:44 | v6 repeat run on held-out v2 [HELDOUT-V2] | Nemotron 3.5 Super VL 120B (NIM) + contextual + hybrid + rerank | 100% (23/23) | 0.779 | failures — none |
| 2026-12-04 17:44 | v6, model comparison: Nemotron 3.5 Lightning on held-out v2 [HELDOUT-V2] | Nemotron 3.5 Lightning 30B (NIM) + contextual + hybrid + rerank | 100% (23/23) | 0.779 | failures — none |
| 2026-12-04 18:14 | v7a: customer-facing voice in the system prompt (REGRESSION: replies claimed actions before calling the tools; caught by the said-vs-did flag) | Nemotron 3.5 Super VL 120B (NIM) + contextual + hybrid + rerank | 86% (19/22) | 0.930 | failures — reasoning: T02, T08, T19 |
| 2026-12-04 18:19 | v7b: customer voice + act-before-describing prompt + said-vs-did guard in the graph (unbacked claims are sent back to the model once) | Nemotron 3.5 Super VL 120B (NIM) + contextual + hybrid + rerank | 100% (22/22) | 0.930 | failures — none |
| 2026-12-04 18:25 | v7 frozen (customer voice + said-vs-did guard) on held-out v2 [HELDOUT-V2] | Nemotron 3.5 Super VL 120B (NIM) + contextual + hybrid + rerank | 96% (22/23) | 0.779 | failures — reasoning: V17 |
| 2026-12-04 18:26 | grader fix: expand contractions before reply matching (V17 "aren't allowed" was correct); v7 held-out v2 run rescored, no agent change [HELDOUT-V2] | Nemotron 3.5 Super VL 120B (NIM) + contextual + hybrid + rerank | 100% (23/23) | 0.779 | failures — none |
| 2026-12-04 18:32 | v7 repeat run on held-out v2 (said-vs-did guard corrected V10 and V23; both passed) [HELDOUT-V2] | Nemotron 3.5 Super VL 120B (NIM) + contextual + hybrid + rerank | 100% (23/23) | 0.779 | failures — none |
