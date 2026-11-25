CHECKER: CK-2 tokenizer-targets   WAVE: W1   VERDICT: PASS
EVIDENCE: infra/pg/stagediff_models.py:34 — V_SHARED = 151669 is the only slice constant; every slice site uses it; len(tok) for the pinned C0 tokenizer is exactly 151669.
EVIDENCE: infra/pg/stagediff_items.py:96-117 — context_split recomputed over all 255 B1-beh lines: ids(prompt) + target_ids_in_context == ids(prompt_raw + target), prompt kept its space iff the joint encoding is prefix-stable, 0 mismatches; the 80 space-keeping prompts are exactly the digit targets.
EVIDENCE: studies/stagediff/results/w1/bat-C0/2/out/samples/B1-beh__clean.jsonl:1-255 — scorable == (len(target_ids_in_context)==1) (0 exceptions), correct is None iff not scorable (119 = 255−136), correct == (top_id == target_ids[0]), correct_first == (top_id == first_ids[0]).
EVIDENCE: studies/stagediff/results/w1/bat-C0/2/out/metrics.json:controls.item_counts — recomputed with the real tokenizer, byte-identical: beh scorable 85/19/32 = 136 (discovery 63), int 84/107/55/99/97/96 = 538, dropped_intermediates 15 recorded.
EVIDENCE: studies/stagediff/results/w1/bat-C0/2/out/per_item/B1-int_logitlens.json — 538 profiles, 909 rank rows == 909 scored intermediates, every candidate id single-token and < V_SHARED, min-over-synonyms live for order-ops, target-set readout_idx == len(prompt_ids)−1.
FLAG DETAIL: none.
FIX: none required; the stale module docstring (unconditional rstrip) was refreshed by the executor the same day.
(Explore subagent, 2026-09-05T02:41Z; saved verbatim, condensed paths.)
