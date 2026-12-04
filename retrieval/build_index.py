"""Build (or refresh) the contextual-retrieval index, then sanity-check it.

    uv run python -m retrieval.build_index            # generate missing prefixes, then check
    uv run python -m retrieval.build_index --force    # regenerate every prefix
    uv run python -m retrieval.build_index --check    # skip generation (no API key needed)
    uv run python -m retrieval.build_index --check --split heldout-v2   # score the frozen held-out queries

Step 1 calls the LLM once per chunk that has no cached prefix (Part 4.2) and writes
retrieval/cache/contextual_chunks.json. Step 2 runs every eval task's policy_query through
each retrieval configuration and prints its precision, recall, MRR and nDCG at 3, with no
LLM calls. This is the guide's "print the ranked ids after each stage and check them" step.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import config
from eval.metrics import evaluate_retrieval
from retrieval.chunking import chunk_all, load_policy_documents
from retrieval.pipeline import (FULL, NO_CONTEXT, NO_RERANK, PLAIN_VECTOR_ONLY, VECTOR_ONLY,
                                Retriever, load_chunks)

ABLATIONS = [PLAIN_VECTOR_ONLY, VECTOR_ONLY, NO_RERANK, NO_CONTEXT, FULL]


def retrieval_table(tasks: list[dict], show_misses: bool = True) -> list[dict]:
    rows = []
    print(f"\n{'Retrieval config':<38} {'P@3':>6} {'R@3':>6} {'MRR':>6} {'nDCG@3':>7}")
    for cfg in ABLATIONS:
        res = evaluate_retrieval(tasks, Retriever(cfg))
        a = res["avg"]
        rows.append({"config": cfg.name, **{k: round(v, 3) for k, v in a.items()}, "n": res["n"]})
        print(f"{cfg.name:<38} {a['precision@3']:>6.3f} {a['recall@3']:>6.3f} {a['mrr']:>6.3f} {a['ndcg@3']:>7.3f}")
        if show_misses and cfg == FULL:
            misses = [t for t in res["per_task"] if t["recall@3"] < 1]
            for t in misses:
                print(f"    partial/miss {t['id']}: top-3 = {t['retrieved']}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="regenerate every contextual prefix")
    parser.add_argument("--check", action="store_true", help="only run the retrieval check (no LLM calls)")
    parser.add_argument("--split", default="dev", choices=["dev", "heldout", "heldout-v2"],
                        help="dev = the queries retrieval was tuned on; heldout = the frozen set")
    args = parser.parse_args()

    if not args.check:
        if os.getenv(config.API_KEY_ENV):
            from retrieval.contextual import generate_contexts

            print(f"Generating contextual prefixes with {config.CONTEXT_MODEL} (cached ones are skipped)…")
            n = generate_contexts(chunk_all(), load_policy_documents(), force=args.force)
            print(f"Generated {n} new prefix(es).")
        else:
            print(f"{config.API_KEY_ENV} not set: using cached prefixes only.")

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        chunks, _ = load_chunks()
    print(f"{len(chunks)} chunks, {sum(1 for c in chunks if c['context'])} with a contextual prefix.")

    task_file, out_name = {"dev": ("tasks.json", "retrieval_ablation.json"),
                           "heldout": ("tasks_heldout.json", "retrieval_ablation_heldout.json"),
                           "heldout-v2": ("tasks_heldout_v2.json", "retrieval_ablation_heldout_v2.json")}[args.split]
    tasks = json.loads((config.EVAL_DIR / task_file).read_text(encoding="utf-8"))
    print(f"Split: {args.split} ({task_file})")
    rows = retrieval_table(tasks)
    config.write_json(config.RESULTS_DIR / out_name, rows)
    print(f"\nSaved {config.RESULTS_DIR / out_name}")


if __name__ == "__main__":
    main()
