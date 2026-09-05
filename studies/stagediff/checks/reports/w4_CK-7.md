CHECKER: CK-7 numbers   WAVE: W4   VERDICT: FLAG
EVIDENCE: RESULTS.md R5 "flip-to-alternative 0 everywhere" vs verdict pairs.*.I3.child.positive_control.flip_to_alt_swap.rate = 0.077 (H5′ child), 0.067 (H5 child), 0.037 (H4 parent), 0.043, 0.029 — only the H1/H5/H5′ parent sides are 0.
EVIDENCE: RESULTS.md "2,955 action/depth rows" resolved to no artifact key.
EVIDENCE: JOURNAL unblind entry "½·L_beh 0.204" vs verdict hops.H5p.L.half_L_beh = 0.20454 (truncated, not rounded).
EVIDENCE: RESULTS.md R4 "logit lens pass@10 0.20–0.22" vs C6 0.195 / C5 0.197 (range 0.19–0.22).
EVIDENCE: RESULTS.md R3 band norms "22–105" vs per-hop band ranges 16–57 (H5) and 82–109 (H5′).
FLAG DETAIL: One categorical claim contradicted by its artifact on five of eight arm-sides, one figure with no artifact, three last-digit/endpoint slips; every headline number (Δ's, CIs, p's, R's, TRACE, ROT, L_int, I3, floors, head deltas, perplexities, preflight) matched.
FIX: Restate flip-to-alt per side, source the head-row count, round 0.205, restate the two ranges.
CHECKED: 143 numbers, 5 mismatches
(Explore subagent, 2026-09-05T05:47Z. RESPONSE same hour: all five rendered from verdict.json by the renderer — flip-to-alt per side, `rows_above_shared_prefix` from the battery manifests (n_lm_head_rows), ranges computed; the journal carries a dated correction for 0.205.)
