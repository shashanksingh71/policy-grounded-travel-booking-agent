"""Checks that eval/tasks.json is internally consistent, so evals never fail because of a typo."""
import json
import re

import config
from agent.state import BASE_BOOKINGS, build_db
from retrieval.chunking import chunk_all

TASKS = json.loads((config.EVAL_DIR / "tasks.json").read_text(encoding="utf-8"))
CHUNK_IDS = {c["chunk_id"] for c in chunk_all()}
FIELDS = set(next(iter(BASE_BOOKINGS.values())))


def test_task_ids_unique_and_enough_tasks():
    ids = [t["id"] for t in TASKS]
    assert len(ids) == len(set(ids)) >= 15


def test_every_labelled_chunk_exists():
    for t in TASKS:
        for cid in t["relevant_policy_chunks"]:
            assert cid in CHUNK_IDS, f"{t['id']}: unknown chunk {cid}"
        assert bool(t["relevant_policy_chunks"]) == bool(t["policy_query"]), t["id"]


def test_goal_and_start_states_use_real_fields_and_bookings():
    for t in TASKS:
        db = build_db(t["starting_state"])
        for state in (t["starting_state"], t["goal_state"]):
            for bid, fields in state.items():
                assert bid in db, f"{t['id']}: {bid}"
                assert set(fields) <= FIELDS, f"{t['id']}: {set(fields) - FIELDS}"


def test_instruction_mentions_the_bookings_it_changes():
    for t in TASKS:
        mentioned = set(re.findall(r"BK-\d+", t["instruction"]))
        assert set(t["goal_state"]) <= mentioned, t["id"]
