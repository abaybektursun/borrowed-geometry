CHECKER: CK-6 samples   WAVE: W1   VERDICT: PASS
EVIDENCE: studies/stagediff/results/w1/bat-{C0,C1}/2/out/samples/B1-beh__{clean,bosflip}.jsonl:1-255 — prompt == raw or raw.rstrip(" ") for 255/255 (80 kept / 77 rstripped among 157 space-ending raws), decode round-trips for all 1020 lines, top_p ∈ (0,1]; correct true/false/None = C0 clean 72/64/119, C0 bosflip 73/63/119, C1 clean 66/70/119, C1 bosflip 61/75/119.
EVIDENCE: B2__{clean,bosflip}.jsonl:1-60 — prompt_tail ends "Answer:" 60/60, four scored entries with mean==sum/n_tok, pred==argmax 60/60, correct==(pred==answer); counts 37/23/0, 37/23/0, 37/23/0, 36/24/0.
EVIDENCE: B3__clean.jsonl:1-3 — nll_per_token, model_top_token_text, gold, p ∈ (0,1]; correct None by design.
EVIDENCE: B1-int__logitlens.jsonl:1-2 — 36 ranks, band_min_rank == min(ranks[12:32]) (C0 4/55, C1 3/17), hit_k10 == correct → 1 true / 1 false per file.
EVIDENCE: every bosflip hash is in its clean arm with byte-identical prompt (B1-beh 255/255, B2 60/60).
FLAG DETAIL: none.
FIX: none required.
PENDING: I1, I2, I3 (W3).
(Explore subagent, 2026-09-05T02:42Z; saved verbatim, condensed.)
