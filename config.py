"""Central configuration — the one place that knows which provider and models this project uses.

Everything provider-specific (NVIDIA NIM, model ids) lives here
or in agent/llm.py.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads .env and sets NVIDIA_API_KEY — must run before any ChatNVIDIA(...)

# Windows consoles default to cp1252; print UTF-8 so ₹, → and emoji don't crash output.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass

ROOT = Path(__file__).resolve().parent
POLICIES_DIR = ROOT / "policies"
CACHE_DIR = ROOT / "retrieval" / "cache"
EVAL_DIR = ROOT / "eval"
RESULTS_DIR = EVAL_DIR / "results"

# ---- LLM provider ---------------------------------------------------------------
PROVIDER = "nvidia-nim"
API_KEY_ENV = "NVIDIA_API_KEY"

# Model that runs the agent by default. Nemotron 3.5 Super matches Nemotron 3 Ultra's accuracy on the
# held-out set at ~1/7 of the latency on the free NIM trial (8 s vs 54 s per task; see eval/HELDOUT.md).
AGENT_MODEL = os.getenv("AGENT_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
# Comparison model for Part 7: the frontier-scale Nemotron 3 Ultra.
# (nemotron-3-super-120b-a12b and nemotron-3-nano-30b-a3b reached end of life on NIM in Sep/Oct 2026.)
COMPARE_MODEL = os.getenv("COMPARE_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
# Small, cheap comparison model: as accurate as Super on held-out v2 after the v6 fixes, but ~2.5x slower
# on the free trial (it writes ~2x the tokens) and 82% vs 89-93% on held-out v1.
SMALL_MODEL = os.getenv("SMALL_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
# Model that writes the contextual prefixes (Part 4.2). Offline bulk job, run with thinking off.
CONTEXT_MODEL = os.getenv("CONTEXT_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
# Nemotron 3's reasoning ("thinking") mode for the agent: better decisions, slower replies.
AGENT_THINKING = os.getenv("AGENT_THINKING", "on").lower() in {"on", "1", "true", "yes"}
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "4096"))  # room for reasoning plus the reply

# Human-readable labels used in result tables.
MODEL_LABELS = {
    "nvidia/nemotron-3-ultra-550b-a55b": "Nemotron 3 Ultra 550B (NIM)",
    "nvidia/nemotron-3.5-super-vl-120b-a12b": "Nemotron 3.5 Super VL 120B (NIM)",
    "nvidia/nemotron-3.5-lightning-30b-a3b": "Nemotron 3.5 Lightning 30B (NIM)",
}

# ---- Local retrieval models (free, run on your CPU) -------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RETRIEVE_K = int(os.getenv("RETRIEVE_K", "10"))  # candidates from hybrid search
TOP_N = int(os.getenv("TOP_N", "5"))  # chunks handed to the LLM after reranking (v3: was 3; 5 surfaces exception rules like the year-end blackout)

# ---- Mock world -------------------------------------------------------------------
# The mock booking world uses a frozen "now", so "departure is in 22 hours" is true
# every time the eval runs, not just today. Override with MOCK_NOW=YYYY-MM-DDTHH:MM.
NOW = datetime.fromisoformat(os.getenv("MOCK_NOW", "2026-12-09T10:00"))

# ---- Agent loop / eval ------------------------------------------------------------
RECURSION_LIMIT = 16  # max graph steps per user turn (stops runaway tool loops)
EVAL_SLEEP_S = float(os.getenv("EVAL_SLEEP_S", "3"))  # pause between eval tasks (free-tier RPM)
MAX_RETRIES = 6  # SDK-level retries with backoff on 429 / 5xx


def write_json(path: Path, obj) -> None:
    """Write pretty UTF-8 JSON with LF line endings (identical on Windows and macOS/Linux)."""
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def require_api_key() -> None:
    """Fail early with a readable message instead of a 401 stack trace."""
    if not os.getenv(API_KEY_ENV):
        raise SystemExit(
            f"{API_KEY_ENV} is not set. Copy .env.example to .env and paste your key "
            f"after '{API_KEY_ENV}=' (see README → Setup)."
        )
