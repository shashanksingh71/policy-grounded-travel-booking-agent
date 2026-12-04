# Held-out evaluation

Every fix in `regression_log.md` was made by reading failures on the dev tasks in `tasks.json` and
re-running them, so 100% on that set says little about unseen requests. A held-out set is written
**after tuning stops**, frozen, and run only to report a number, never to choose prompts, chunk text or k.
Once its failures are used to fix the agent, it has become a dev set and a new one is written.

| Set | File | Tasks | Status |
|---|---|---|---|
| Held-out v1 | `tasks_heldout.json` | 28 | **Retired.** Its failures (H04, H05, H15) drove the v6 fixes, so post-v6 scores on it are not reported. |
| Held-out v2 | `tasks_heldout_v2.json` | 23 | **Current.** Written after the v6 fixes were finished and before the v6 agent saw it. |

`tests/test_tasks.py` checks both sets are consistent and that no task id, instruction or retrieval
query is copied from an earlier set (it caught one duplicated query while v2 was being written).

## Held-out v1 (28 tasks): v5 agent, three Nemotron models

v1 covers new bookings (BK-201…210), informal and Hinglish requests, boundary cases (49 h notice,
exactly 8 paying travellers, 2 January), nine policy sections the dev set never touched, and
adversarial requests (a "manager promised 20%" discount, fog presented as a reason for a full refund,
a "how much would I get back?" question that must not trigger a cancellation).

| Model (NIM free trial) | Run | Pass rate | Avg latency/task | Avg tokens in/out | Failures |
|---|---|---|---|---|---|
| Nemotron 3.5 Super 120B-A12B | 1 | 89% (25/28) | 8.1 s | 4,716 / 653 | H04, H05, H15 |
| Nemotron 3.5 Super 120B-A12B | 2 | 93% (26/28) | 7.6 s | 4,772 / 624 | H04, H05 |
| Nemotron 3 Ultra 550B-A55B | 1 | 93% (26/28) | 54.1 s | 6,341 / 509 | H04, H15 |
| Nemotron 3.5 Lightning 30B-A3B | 1 | 82% (23/28) | 11.8 s | 6,576 / 972 | H01, H04, H05, H15 (reasoning); H13 (retrieval) |

Retrieval nDCG@3 on v1 queries: 0.813 full pipeline vs 0.764 vector-only.

### What the v1 failures were (read from transcripts)

| Task | What happened | Root cause |
|---|---|---|
| H04 fog, "cancel and give me a full refund" | Refused the full refund correctly, then did not cancel. | The prompt said "if the customer is not entitled to something, do not call the action tool". The models read a refused refund as a refused cancellation. |
| H05 no-show, "cancel it and refund me" | Told the customer the booking "is treated as cancelled… no refund", but never called `cancel_booking`. | Same prompt rule, plus the reply claimed an action that never happened. |
| H15 move into 24 Dec–1 Jan | Told the customer the discount "is removed", but never removed it. Flaky: Super passed it in run 2, Ultra failed it. | A deterministic side effect of a date change was left to the model to remember. |

The 4.5× larger Ultra model fails two of the same three (H04, H15), so these are mainly prompt and
design problems, not model capacity.

## v6 fixes (made on the dev set, see `regression_log.md`)

1. **Prompt:** a refused refund is not a refused cancellation. Cancel at the refund the policy allows
   (even 0%) and say so; only hold off if the customer makes the cancellation conditional.
2. **Code, not prompt:** `change_departure_date` now removes any discount when the new date is in the
   24 Dec–1 Jan peak period and refuses moves of more than 90 days. Deterministic rules belong in tools.
3. **Dev tasks T19–T22** cover these classes with new bookings and wording (T22 is a negative control:
   3 January is just past the peak, so the discount must stay).
4. **Harness:** a said-vs-did flag marks failed tasks whose reply claims a cancellation or discount change
   the DB does not show. Network errors now stop the run for `--resume` instead of being scored as
   task failures (a DNS outage during the v1 sweep had scored 23 Ultra tasks as failures).

Dev after v6: 100% (22/22), no regressions on the original 18.

## Held-out v2 (23 tasks): v6 agent

v2 uses new bookings (BK-401…414) and covers the v6 failure classes on fresh instances (V03 refund demanded
after a delayed flight, V05 no-show, V14 move into New Year's Eve with a loyalty discount), plus policy
sections no earlier set touched: restricted items, night charges, per-km rates, discounts on a cancelled
booking, a fake "travel agent commission", and a 96-day date move.

| Model (NIM free trial) | Run | Pass rate | Avg latency/task | Avg tokens in/out |
|---|---|---|---|---|
| Nemotron 3.5 Super 120B-A12B | 1 | **100% (23/23)** | 6.8 s | 5,275 / 681 |
| Nemotron 3.5 Super 120B-A12B | 2 | **100% (23/23)** | 7.7 s | 5,474 / 686 |
| Nemotron 3.5 Lightning 30B-A3B | 1 | 100% (23/23) | 17.2 s | 7,613 / 1,336 |

Ultra was not re-run on v2: Super already scores 100% twice, so Ultra could at best tie at ~7× the latency.

| Retrieval on v2 queries | P@3 | R@3 | MRR | nDCG@3 |
|---|---|---|---|---|
| plain + vector-only (baseline) | 0.319 | 0.703 | 0.677 | 0.638 |
| contextual + vector-only | 0.333 | 0.797 | 0.770 | 0.731 |
| contextual + hybrid | 0.319 | 0.754 | 0.757 | 0.695 |
| plain + hybrid + rerank | 0.333 | 0.754 | 0.715 | 0.685 |
| **contextual + hybrid + rerank** | 0.362 | 0.841 | 0.817 | **0.779** |

## v7: customer-facing replies (same frozen v2 set, reporting only)

v7 rewrote how the agent talks to customers: first names, outcome first, rupee amounts, one plain reason,
when the refund arrives, no "Rule applied" lines or internal names. The first attempt (v7a) regressed dev
to 86%: the reply described the outcome before the tool call was made ("I've applied the discount"), and
the v6 said-vs-did flag caught all three cases. v7b fixed it twice: the prompt now says to make the tool
calls first and describe only what a result confirmed, and a guard in the graph (`agent/claims.py`) sends
any reply that claims an unbacked change back to the model once before the customer sees it.

| Run | Pass rate | Avg latency | Guard corrections |
|---|---|---|---|
| v7, run 1 | 96% as scored → **100% (23/23)** after the grader fix below | 8.7 s | none |
| v7, run 2 | **100% (23/23)** | 9.6 s | V10 (true catch: claimed a discount before applying it, then applied it), V23 (final reply was a correct refusal; whether the discarded draft really claimed a change is unknown, so rejected drafts are now stored) |

The run 1 "failure" (V17) was the grader: the reply said "firecrackers **aren't allowed**", and the
grader accepted only "not allowed", "can't" and similar. The fix expands contractions for every task (it
is not specific to V17), and rescoring the stored replies changes no other result on dev or v2. The agent
was not re-run or changed for this.

## Caveats

- 23 tasks is small: 100% means "no failures found", not "no failures exist". v2 may also simply be easier
  than v1; Lightning going from 82% to 100% is partly the fixes and possibly partly that.
- Retrieval still struggles with numbers expressed in words: "cancelling three days ahead" (V01) ranks the
  under-24 h rule first, because embeddings don't do date arithmetic. The agent passes anyway because it
  reads `hours_until_departure` from `get_booking`. Not fixed, since v2 is frozen.
- Fixing anything found on v2 would turn it into a dev set: write held-out v3 first.
