"""Part 4.2: Contextual Retrieval prefixes (Anthropic's technique).

Before a chunk is embedded or indexed, an LLM writes 1–2 sentences saying where the chunk
sits in its document, and that sentence is prepended. Without it, "Under 24 hours before
departure: No refund" could belong to either the cancellation policy or the date-change
policy; with it, the chunk says which one.

Prefixes are generated once, offline, and cached in retrieval/cache/contextual_chunks.json.
Each cache entry is keyed by the hash of (model, whole document, chunk), so editing a policy
file regenerates only the chunks that changed. The cache is committed, so a fresh clone can
search without spending any API calls.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings

import config

CONTEXT_PROMPT = """<document>
{whole_document}
</document>
Here is the chunk we want to situate within the whole document:
<chunk>
{chunk_content}
</chunk>
Give a short, succinct context (1-2 sentences) to situate this chunk within the overall document, for the purpose of improving search retrieval. Answer only with the context."""

CACHE_FILE = config.CACHE_DIR / "contextual_chunks.json"


def _key(model: str, whole_document: str, chunk_text: str) -> str:
    return hashlib.sha256(f"{model}\x00{whole_document}\x00{chunk_text}".encode()).hexdigest()[:16]


def _load_cache() -> dict:
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def _save_cache(cache: dict) -> None:
    config.write_json(CACHE_FILE, cache)


def _clean(context: str) -> str:
    # Reasoning models sometimes wrap their answer in <think>…</think>; keep only the answer.
    if "</think>" in context:
        context = context.split("</think>", 1)[1]
    return " ".join(context.split())


def generate_contexts(chunks: list[dict], documents: dict[str, str], force: bool = False,
                      model_name: str | None = None, sleep_s: float = 2.1) -> int:
    """Call the LLM for every chunk that has no cached prefix. Returns how many were generated."""
    from agent.llm import get_bulk_model  # imported here so retrieval works without an API key

    model_name = model_name or config.CONTEXT_MODEL
    llm = get_bulk_model(model_name)
    cache = _load_cache()
    generated = 0
    for chunk in chunks:
        whole = documents[chunk["doc"]]
        key = _key(model_name, whole, chunk["text"])
        entry = cache.get(chunk["chunk_id"])
        if entry and entry.get("key") == key and not force:
            continue
        prompt = CONTEXT_PROMPT.format(whole_document=whole, chunk_content=chunk["text"])
        context = _clean(llm.invoke(prompt).content)
        cache[chunk["chunk_id"]] = {"key": key, "model": model_name, "context": context}
        generated += 1
        print(f"  [{generated}] {chunk['chunk_id']}: {context[:90]}")
        _save_cache(cache)  # save after every chunk, so a rate-limit crash loses nothing
        time.sleep(sleep_s)  # stay under free-tier requests-per-minute limits
    return generated


def attach_contexts(chunks: list[dict], documents: dict[str, str]) -> list[dict]:
    """Add 'context' and 'contextualized_text' to every chunk from the cache.

    If a chunk has no cached prefix (cache missing, or the policy was edited and build_index has
    not been re-run), it falls back to its raw text and a warning is printed.
    """
    cache = _load_cache()
    missing = []
    for chunk in chunks:
        entry = cache.get(chunk["chunk_id"])
        if entry and entry.get("key") == _key(entry.get("model", ""), documents[chunk["doc"]], chunk["text"]):
            chunk["context"] = entry["context"]
            chunk["contextualized_text"] = f"{entry['context']}\n\n{chunk['text']}"
        else:
            missing.append(chunk["chunk_id"])
            chunk["context"] = ""
            chunk["contextualized_text"] = chunk["text"]
    if missing:
        warnings.warn(
            f"{len(missing)} chunk(s) have no cached contextual prefix and use their raw text. "
            "Run `uv run python -m retrieval.build_index` to generate the prefixes.",
            stacklevel=2,
        )
    return chunks


def add_context(whole_document: str, chunk: dict, llm=None) -> dict:
    """The guide's single-chunk version, kept for reference and for experiments."""
    if llm is None:
        from agent.llm import get_bulk_model

        llm = get_bulk_model()
    prompt = CONTEXT_PROMPT.format(whole_document=whole_document, chunk_content=chunk["text"])
    context = _clean(llm.invoke(prompt).content)
    chunk["contextualized_text"] = f"{context}\n\n{chunk['text']}"
    return chunk
