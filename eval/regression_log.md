# Regression log

One row per full-suite run (`uv run python -m eval.harness --log "what changed"`).
Each fix is followed by a re-run of the **whole** task set, so anything it broke elsewhere shows up.

| Date | Version / change | Config | Pass rate | nDCG@3 | Notes |
|---|---|---|---|---|---|
