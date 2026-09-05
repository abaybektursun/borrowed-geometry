CHECKER: CK-6 samples   WAVE: W3   VERDICT: FLAG
EVIDENCE: results/w3/{pair-H1/3,H4/2,H5/2,H5p/1}/out/samples/B1-beh__*.jsonl — 13 arms × 4 cells, 255 lines each, hash sets identical to `child`, prompts byte-identical per hash, prompt == raw or raw.rstrip(" ") (0 mismatches), top_p ∈ (0,1] for 13 260/13 260 lines.
EVIDENCE: B1-beh/B2 discovery counts (true/false) parent, child: H1/3 35/28, 32/31 and 36/22, 36/22; H4/2 28/35, 23/40; H5/2 23/40, 14/49; H5p/1 23/40, 13/50 — every file has ≥ 1 true and ≥ 1 false; no sample-gap events.
EVIDENCE: samples/B2__*.jsonl — 60 lines/arm; the 57 tracked hashes identical across all 13 arms with byte-identical prompt_tail; pred == argmax mean_logprob and correct == (pred == answer) for 3120/3120.
EVIDENCE: samples/I3__{parent,child}.jsonl — one hit and one miss line per file (α = 1 fixed), hashes present once in the 128-record per_item/I3_*.json with matching fields.
EVIDENCE: no `samples/B1-int-pair__*.jsonl` in any of the four cells although per_item profiles exist for the three lens arms (stagediff_pair.py never called bank.sample there).
FLAG DETAIL: The W3 pair job banked no samples for the B1-int-pair readout, so §6.8 is triggered for that readout as banked.
FIX: Add the bank.sample calls for the three arms; re-emit samples for the four W3 cells from the banked per_item profiles.
PENDING: ROT and TRACE bank hop-level aggregates only (top-25 tokens at the best cell for TRACE; no per-token cosines for ROT).
(Explore subagent, 2026-09-05T05:36Z. RESPONSE same hour: `stagediff_pair.py` now writes one hit and one miss per lens arm (dry-run shows the files); the four W3 cells got `out/samples_derived/B1-int-pair__<arm>.jsonl` generated offline from per_item + the frozen item builder with a provenance line per record and a README — the original `out/samples/` directories are untouched. The B1-int-pair readout on MolmoAct2 hops is already VOID through the fit-cell stamps; on H1 it is a valid confound reading with derived samples.)
