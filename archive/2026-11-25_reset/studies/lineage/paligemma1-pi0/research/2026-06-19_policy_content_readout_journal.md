# policy-content-readout — live research journal

Judgment trace (distinct from `run.log`/`events.jsonl`). Each entry: date · what changed · why · what's
now open. Predictions are logged BEFORE the contrast unblinds (HARKing guard + blind-analysis provenance).
Prereg: `2026-06-19_policy_content_readout_prereg.md`. Branch `science/policy-content-readout` off `1099e90`.

---

## 2026-06-19 — implementation built; reuse ledger verified; weight-free dry-run green

**What changed.**
- Verified the ENTIRE §13 reuse ledger against the tree by hand AND a 5-agent cross-check workflow:
  every REUSED symbol EXISTS_AS_CLAIMED (`mmlu_cloze:517`, `mmlu_choice_logits:253`, `mmlu_accuracy:65`,
  `_build_ownembed_model:55`, `build_swapback_sd:36`, `prefix_decoder_sd`, `load_swapback_model`,
  `remap_backbone_lm:18`, `matched_random_delta:156`, `is_discovery:210`, `qa_item_hash:33`,
  `vlat_retention._random_decoder_sd:45`/`_bare_decoder:35`, `boot_s_text:134`).
- Two ledger corrections folded in (verify-from-artifact, not from prose):
  (1) the FLOOR the OWN-EMBED anchor (24.33) actually used is `vlat_retention._random_decoder_sd`, NOT
      `swap_back.random_decoder_state_dict` — I reuse the former for anchor-consistency.
  (2) the matched-random-ΔW null must use `gain_routing.matched_random_delta` (base decoder + Gaussian Δ
      matched to π0's REAL per-matrix Frobenius ΔW), NOT `_random_decoder_sd` (that is the FLOOR — full
      replacement). A sub-agent suggested the latter; it is the wrong null. Implemented the former.
- Wrote `infra/aws_pg/jobs/policy_content_readout.py` (the NEW orchestration job, mirrors
  `ownembed_retention.py`) + `infra/aws_pg/jobs/pcr_dryrun.py` (weight-free logic gate).
- **Gate 3 (weight-free dry-run) GREEN** locally (torch 2.11): λ-recompute (λ=1 mean-rank vs λ=0 sum-rank),
  label-shuffle→0.264≈chance, Frobenius-matched ΔW (‖out−base‖=‖target−base‖ per matrix; 1-D kept at base),
  paired item-bootstrap brackets the analytic contrast, clean discovery/confirmation partition, and all
  three verdict scenarios (H_head / H_genuine / H_readout-hardness) resolve from planted summaries.

**Why.** The MDE (§3) is cloze-vs-MCQ on π0/π0.5 under own-embed against base CEILING + random FLOOR,
with the matched-random-ΔW arm as the readout-hardness killer. Building the harness IS a spec-validation
phase: it confirmed the reuse surface is real and the pure logic is correct before any GPU spend.

**Scope decision (simplicity-first; research-spec #11).** Default arms = **base, floor, π0, π0.5,
matched_dw** — the 5 that decisively settle the verdict + the readout-hardness confound. PG1 (a *secondary*
lineage ceiling in §5/§11) is made OPTIONAL, not wired in v1: its own-embed extraction is fragile
(PaliGemma submodule nesting is transformers-version-dependent; `_lm_decoder_sd` bundles `embed_tokens`
that must be stripped) and it does NOT change the verdict (base is the primary CEILING). This is a
pre-freeze refinement of the not-yet-frozen spec; §5/§11 to be annotated accordingly.

**Pre-unblind predictions (logged BEFORE any π0/π0.5 cloze number — including the subset preflight).**
I am deliberately NOT favoring the elegant hypothesis. H_head-on-policy (cloze retained → the §10
"deletion" headline collapses to a REPRICE-style re-pricing story) is the *unifying* outcome, which per
CLAUDE.md epistemics is a reason to scrutinize it HARDER, not to root for it. The cached forgetting-locus
result (VL fine-tuning catastrophically forgets general-LM ppl) is real evidence FOR H_genuine: π0 is the
end of a long lineage (Gemma-1→PG1 VL-pretrain→π0 VLA), far deeper than REPRICE's single Gemma-2 hop, so
content may be genuinely eroded by the policy. Counterweight: cloze is *recognition* (rank 4 candidates),
far easier than production, and often survives heavy forgetting.

My honest prior: **H_genuine ≈ 45% · H_head ≈ 45% · H_readout-hardness ≈ 10%.** Point predictions
(raw accuracy; all to be recomputed in-run, none transcribed as thresholds):

| model (own-embed) | MCQ acc (pred) | cloze acc (pred) | cloze vs [FLOOR,CEILING] (pred) |
|---|---|---|---|
| base gemma-2b (CEILING) | ~40 (anchor 40.97) | ~36–40 | = CEILING |
| random-decoder (FLOOR) | ~24 (anchor 24.33) | ~26–31 (near 4-way chance 25) | = FLOOR |
| matched-random-ΔW | ~26 (likely floored) | ~27–33 | most likely AT/near FLOOR (does NOT reproduce split) |
| **π0** | ~25 (S≈0.048, floored) | **~29–34** | **above FLOOR but below CEILING — leaning H_head, wide** |
| **π0.5** | ~26 (S≈0.074, floored) | **~29–34** | **above FLOOR but below CEILING — leaning H_head, wide** |

Named falsifiers (from §1): cloze ≈ cloze-FLOOR ⇒ H_genuine; cloze ≫ FLOOR ⇒ H_head; matched-ΔW spares
cloze ⇒ H_readout-hardness (neither knowledge verdict supported). The cloze dynamic range (CEILING−FLOOR)
is the live risk — REPRICE's was only ~5pp on Gemma-2; if it is degenerate on Gemma-1 the S_cloze is
low-power and I fall back to raw-accuracy CIs (n≈14k), per §2 intercurrent-event handling.

**What's now open.** Two pre-freeze gates remain (both need the GPU/data, run at preflight §9.2):
(1) cloze dynamic-range gate, (2) vocab/tokenizer-parity gate. Next: subset preflight on AWS `pg` to
reproduce the MCQ anchors, measure the cloze span, run the vocab-parity gate, and validate the own-embed
+ matched-ΔW wiring — before freezing and launching the full n≈14,042 contrast.

---

## 2026-06-19 — subset preflight GREEN (all 3 gates); readout-hardness ruled out; FREEZING

**What changed.** Subset preflight (`results/pcr_preflight`, n_per_subject=8 → 456 items, 5 arms) on an
L40S (H100 pool dry → instant fallback) completed clean (exit 0, self-terminated). All three pre-freeze
gates pass:
- **Gate 2 vocab-parity PASS** — max cloze-candidate token id 236125 < 256000 (n=1824 candidates).
- **Gate 1 cloze dynamic-range PASS** — CEILING(base) 0.4211 − FLOOR(random-dec) 0.2390 = **span 0.182**,
  CI [0.125, 0.239], adequate=True. A *healthy* range (REPRICE's Gemma-2 cloze span was ~5pp); S_cloze
  is usable, not degenerate. The §8 "tiny dynamic range" threat does NOT bind here.
- **Gate 3 label-shuffle PASS** — CEILING cloze collapses to 0.2368 ≈ chance under label permutation →
  the cloze axis tracks answer CONTENT, not a length/position artifact. (Weight-free dry-run already green.)

**Wiring validated end-to-end.** floor MCQ 24.34 reproduces the VLAT anchor 24.33 (random-decoder +
base-embed swapback correct); π0/π0.5 own-embed shells strict-load clean (vocab 257152, 163 keys swapped);
matched-random-ΔW built correctly (126 = 18×7 matrices, ‖ΔW‖_F=630.6 matched to π0's real per-matrix Δ).
base MCQ 45.39 (subset, first-8-per-subject — noisier and higher than the 40.97 full-split anchor; the
full run will land closer).

**Decisive control — readout-hardness RULED OUT (subset).** matched-random-ΔW floors cloze (0.2281, at
chance) AND MCQ → `reproduces_split=False`. A generic decoder change of π0's *full magnitude* does NOT
spare cloze. So any above-floor cloze in the policies is **knowledge-specific**, not generic readout
robustness — H_readout-hardness is falsified on the subset (to be confirmed on the full split).

**Subset signal (noisy, n=456 — NOT the headline; recorded transparently, verdict held for the full split).**
The policies sit LOW on the cloze ladder, opposite the REPRICE Gemma-2 hop:
| arm | MCQ | CLOZE | S_cloze (point) |
|---|---|---|---|
| base (CEILING) | 45.39 | 42.11 | 1.00 |
| floor (FLOOR) | 24.34 | 23.90 | 0.00 |
| matched-random-ΔW | 26.10 | 22.81 | floored (reproduces_split=False) |
| **π0** | 25.88 | **28.73** | **0.265** |
| **π0.5** | 25.00 | **26.10** | **0.121** |
Confirmation-half (n=227): π0 cloze 0.322 [0.260, 0.379]; π0.5 cloze 0.282 [0.225, 0.344]. The
confirmation-half MCQ S is unstable on 227 items (π0 0.194, π0.5 −0.111) — a subset artifact the full
split removes. **Reading (preliminary):** content (cloze) on the deployed policies is only partially-to-
modestly retained and FAR from the CEILING — *unlike* the Gemma-2 single hop where cloze retained ~85%.
With readout-hardness excluded, this leans toward **H_genuine-deletion** (a real single-hop-vs-deployed
dissociation: the content is much more eroded by the end of the Gemma-1→PG1→π0 lineage than after one
hop). I flagged H_head and H_genuine at ~45/45 pre-unblind; the subset nudges toward H_genuine, but it is
noisy and I am NOT calling it until the frozen full-split confirmation half with tight CIs.

**Decision: FREEZE.** All gates green, wiring validated, controls behave. Freezing the prereg at this
commit and launching the full n≈14,042, 5-arm contrast. No decision rule changed (all §6 thresholds were
pre-specified constants; nothing was tuned on the preflight).

**What's now open.** The full-split confirmation-half verdict for π0 and π0.5 (H_head vs H_genuine vs
INDETERMINATE), the matched-ΔW full-split confirmation of readout-hardness exclusion, and whether π0's
modest cloze retention (subset S≈0.27) survives as significantly-above-floor at n≈7k.

---

## 2026-06-19 — UNBLIND (full split, frozen `c0b9186`): H_genuine, with a π0-vs-π0.5 distinction

**The frozen full-split result (n=14,042; confirmation half n=7,453; job exit=0, instance self-terminated).**

| arm (own-embed) | MCQ | S_MCQ | cloze | S_cloze | cloze CI (conf) |
|---|---|---|---|---|---|
| base (CEILING) | 40.97 | 1.00 | 41.80 | 1.00 | — |
| floor (random-dec) | 24.33 | 0.00 | 24.60 | 0.00 | — |
| matched-random-ΔW | 24.69 | 0.02 | 24.48 | floored | reproduces_split=**False** |
| **π0** | 25.15 | 0.049 | **24.16** | **≈0** | [0.234, 0.254] brackets floor |
| **π0.5** | 25.59 | 0.076 | **26.46** | **0.11** | [0.255, 0.275] **excludes floor** |

Base MCQ reproduced the OWN-EMBED anchor 40.97 EXACTLY (instrument validated at n=14k). The subset's
apparent π0 partial retention (28.7) was small-sample noise → full split corrects to 24.16 (at floor).
Holding the verdict for the full split (journal-logged) paid off.

**Frozen §6 verdict: both π0 and π0.5 → H_genuine-deletion** (cloze CI hi < midpoint 0.332; content does
NOT retain toward the ceiling — the §10 deletion does NOT collapse to a REPRICE-style content-survives
story). I do NOT swap the frozen rule. BUT two honest refinements (below) qualify the narrative.

**Robustness (all pass):** (1) λ-robust — π0 cloze−floor = [−0.003,−0.006,−0.004,+0.004] for
λ∈{0,0.5,1,2}, i.e. ≈0 at every length-norm; (2) discovery==confirmation (π0 0.239/0.244, π0.5
0.264/0.265 — no winner's curse); (3) floor valid — at chance (0.246≈0.25), corroborated by matched-ΔW
(0.245) and label-shuffle (0.248≈chance); (4) matched-random-ΔW floors BOTH axes → readout-hardness
RULED OUT on the full split (any residual is knowledge-specific).

**Refinement A — π0 is cleanly erased; π0.5 retains a small, real, knowledge-specific content residual.**
Conditioning on the n=5,869 items the base CEILING ranks cloze-correct (pre-registered F2):
- π0: cloze−floor|base = +0.002 [−0.013,+0.018] (ns); cloze−mcq|base = +0.008 [−0.007,+0.023] (ns) →
  retains NOTHING of base-known content, no content>letter gap. **Clean genuine deletion.**
- π0.5: cloze−floor|base = **+0.114 [+0.098,+0.131]**; cloze−mcq|base = **+0.110 [+0.094,+0.127]** →
  a highly-significant content>letter residual (matched-ΔW gap −0.009 → knowledge-specific, not readout).
  π0.5 retains ~36% conditional cloze vs ~24% letter — a WEAK echo of REPRICE, far below its ~85%.
This π0<π0.5 ordering is consistent with OWN-EMBED's note that π0.5's tied embed moved 27% (a lighter
overwrite). So: π0 = deletion; π0.5 = predominantly deleted, small residual.

**Refinement B — the frozen verdict TEXT "cloze ALSO at FLOOR" is imprecise for π0.5.** Adversarial critic
(statistics lens) correctly flagged: π0.5's cloze CI EXCLUDES the floor (lo 0.255 > floor 0.246), so π0.5
is NOT literally at floor — the rule's H_genuine fired via the ci_excludes_ceiling_retention branch, which
binds "not ceiling-retention," not "at floor." Reported honestly: π0 at floor; π0.5 above floor but far
below midpoint. (A second critic's "+2.4pp label-shuffle bias → re-baseline floor to 0.23" was an
ARITHMETIC ERROR: 0.2477 is 0.23pp BELOW chance 0.25, not above; the floor stands.)

**Critic-before-belief (4 adversarial lenses).** Firewall/HARKing lens: CLEAN (all anchors Gemma-1
recomputed; predictions logged pre-unblind; no rule swap). Statistics lens + floor lens: H_genuine
SURVIVES for π0, π0.5 refined (residual, above). **Interface-artifact lens: refuted=material** — the
prereg §5/§8 "own-vs-base-embed cloze equivalence" control was specified but NOT run (policies read
own-embed only). The MCQ-anchor reproduction validates shell WIRING but not decoder↔embed semantic
compatibility for COMPOSITIONAL cloze; a real concern. Per the user's "no cutting corners" directive I am
CLOSING this control, not hand-waving it.

**Action: base-embed cloze control launched** (`results/pcr_baseembed`, full split): read the π0/π0.5
DECODER under the BASE embed (`SB.load_swapback_model`) and compare own-embed-cloze vs base-embed-cloze.
If both floor → cloze-at-floor is genuine (interface artifact ruled out, H_genuine stands). If base-embed
recovers cloze → the own-embed framing suppressed it → reconsider. Prior expectation: both floor (VLAT
already floored π0/π0.5 decoder under base-embed for MCQ; the decoder co-adapted with its OWN embed, so a
foreign base-embed should be no better for cloze) — but verifying, not assuming.

**What's now open.** The base-embed cloze control result (the last gate on the interface-artifact threat);
then the result doc + RESEARCH_INDEX update.

---

## 2026-06-19 — interface-artifact RULED OUT; result CLOSED

**The own-vs-base-embed cloze control** (`results/pcr_baseembed`, full split, exit=0, self-terminated):
read the π0/π0.5 DECODER under the BASE embed and compare to own-embed cloze.

| policy | own-embed cloze | base-embed cloze | base−own CI | verdict |
|---|---|---|---|---|
| π0 | 0.2416 | 0.2429 | [−0.006, +0.009] | EQUIVALENT, both at floor → not an artifact |
| π0.5 | 0.2646 | 0.2589 | [−0.015, +0.003] | EQUIVALENT → not an artifact |

**Interface-artifact challenge REFUTED by direct measurement.** π0 cloze floors under either embed; π0.5's
small residual is embed-independent (own 26.46 / base 25.89, ns). Cloze-at-floor is a property of the
policy DECODER, not the own-embed framing. (Bonus: ALL own-embed arms reproduced the frozen run EXACTLY —
base 40.97/41.80, floor 24.33/24.60, π0 25.15/24.16, π0.5 25.59/26.46 — a clean reproducibility check.)

**Every adversarial challenge is now addressed:** floor valid (at chance, corroborated by matched-ΔW +
label-shuffle); cloze instrument valid (label-shuffle→chance, span 17pp); readout-hardness ruled out
(matched-ΔW floors both axes); λ-robust; discovery==confirmation; interface-artifact ruled out (this
control); firewall/HARKing clean; reproducible. The π0.5 above-floor residual is reported honestly (not
relabelled — frozen rule kept).

**Final result.** On the deployed π0/π0.5 policies, the CONTENT (cloze) readout is at/near the floor →
GENUINE deletion, not a letter-readout collapse. π0 cleanly erased; π0.5 predominantly erased with a small
knowledge-specific residual. The single-hop-vs-deployed dissociation holds: REPRICE's Gemma-2 single hop
retained ~85% cloze (letter-collapse); the deployed policy retains ~0% (π0) to a sliver (π0.5). The "it's
just a letter-collapse" qualifier does NOT save the policies; OWN-EMBED's "genuine deletion" is confirmed
on the discriminating readout that could have overturned it.

Result doc: `2026-06-19_policy_content_readout_result.md`. Figures F1/F2 + registry. Next: RESEARCH_INDEX
update, then commit.
