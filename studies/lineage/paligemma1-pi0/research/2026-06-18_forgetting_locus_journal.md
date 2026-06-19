# forgetting-locus — live research journal

> Lab-notebook (judgment trace), distinct from machine logs. Each entry: date · what changed · why ·
> what's now open. **Created 2026-06-19 as a catch-up** (process miss: it should have been live from
> day one per the dispositional-journals directive). Entries below are dated to the milestone they
> record, not to creation. Live going forward — append at every milestone, never backfill in batch.

Prereg: `2026-06-18_forgetting_locus_prereg.md` (frozen). Instrument: `infra/aws_pg/jobs/forgetting_locus.py`.

## 2026-06-18 — froze the prereg
- Question (from invariant_core-FUNC = U_unt LIVE/load-bearing + invariant_core = fine-tunes write
  little to U_unt): when a fine-tune forgets, is the forgetting carried by ΔW's small U_unt-reading
  (**core-locus**) or by the rewrite in the complement (**complement-locus**)? FUNC can't tell.
- MDE: post-hoc weight surgery on the 24 cached PG1 fine-tunes — `W_surg = W_ft − ΔW QQᵀ` on q/k,
  measure blank-image ppl recovery per unit ‖ΔW‖ removed, U_unt vs matched-random/bottom-σ. No retrain.
- Decision rule frozen before any contrast (CORE iff U_unt recovers more efficiently than BOTH nulls,
  paired bootstrap over fine-tunes lower-CI>0, and captures ≥1.5× the recoverable-forgetting fraction).
- Froze at `d3d2a48`; weight-free dry-run 4 tests green.
- Open: does the q/k surgery have a forgetting signal to recover at all (pre-mortem H_no-signal)?

## 2026-06-18 — smoke #1 caught a loader/precision bug (fail-fast win)
- The first GPU smoke aborted at the extraction-consistency assert (max 0.00157). Two real problems it
  exposed: FUNC's `_load_full_pg1` hardcodes the BASE repo (can't load fine-tunes) **and** bf16
  full-model weights differ from the canonical fp64 `_load_decoder` weights by bf16 roundoff — building
  U_unt/ΔW from bf16 would diverge from FUNC's fp64 subspace.
- Fix: repo-agnostic `_load_full`; build U_unt AND ΔW from fp64 decoder weights (FUNC-identical
  subspace); keep the bf16 forward; one download per ft (decoder + full share cache). `cd715a2`.

## 2026-06-18 — smoke #2 passed end-to-end (wiring validated; two real signals)
- Full surgery→verdict path ran on 3 ft. Preflight clean (proj 1e-15, MMLU 22.81, base_ppl 23.07@8w).
- **Real signal 1:** VL fine-tunes DO forget general LM ppl — vqav2 +43, gqa +6.4, ai2d +0.87. So
  H_no-signal is not triggered; there is a forgetting signal to work with.
- **Real signal 2:** U_unt removal fraction ≈ 0.000 (the consensus-untouched band carries ~0% of ΔW,
  exactly as invariant_core predicts) — so the crux is precisely "does removing that *tiny* slice
  recover disproportionate capability?"
- Open: the smoke (3 layers, 8 windows) is wiring-only; need the full 18-layer / 120-window run.

## 2026-06-19 — full run #1 TIMED OUT (perf), then fixed
- The 24-ft run hit exit=137 (SIGKILL at the 420-min budget) with only 7/24 ft done in Pass 1 — ppl
  never populated, surgery never ran. Diagnosis from the raw log: the reused `_ppl_blankimg` forward
  used **eager** attention (FUNC needed it for hooks; this job patches WEIGHTS, not activations), ~tens
  of minutes per ft over 120 windows.
- Fix: `attn_implementation="sdpa"` (~5-10× the forward), pre-check ranking on `--n-precheck`=40 windows
  (recompute the 120-window baseline only in the surgery pass), `--max-surgery`=10 cap (logged, no
  silent truncation), per-phase timing. `c8a334b`. Dry-run still green.
- base_ppl at 120 windows = **22.426**, exactly FUNC's 22.43 — strong instrument cross-check.
- Open: confirm the real per-ft cost at production settings before re-launching 24 ft.

## 2026-06-19 — timed probe launched (3 ft, production settings)
- `results/forget_probe`: 3 ft, all 18 layers, 120/40 windows, k=32/128, sdpa — to measure per-ft time
  and confirm sdpa works on PaliGemma-1 before the 24-ft run.

## 2026-06-19 — probe timing: sdpa confirmed, bottleneck is download (the perf theory was right)
- Per-ft Pass-1 breakdown: **decoder download ~100s | full-load 1s | ppl(40w) 3s**. So eager attention
  was the killer (~15s/window inferred → sdpa ~0.075s/window, ~200×); the remaining cost is just the HF
  download (~100s/ft). Projected 24-ft run: Pass 1 ~42 min + capped surgery ~40 min ≈ **~90 min** (was
  >7h, timed out). Budget 300 min is ample.
- Probe PRECHECK (40 windows): vqav2 +22.6, gqa +1.7 forget; ai2d <1.0 (dropped). sdpa works on
  PaliGemma-1 (no error). Surgery running at 120 windows — validates the full path before the 24-ft run.
- Open: probe verdict (2-ft, validation only), then launch the real 24-ft run.

## 2026-06-19 — probe verdict exposed a DESIGN CONFOUND (the probe earned its keep)
- Probe surgery (120 windows, validation): vqav2 ft_ppl=67.54, **fullqk_rec = −21.66** — removing the
  fine-tune's ENTIRE q/k change (q/k→base) makes general ppl WORSE (67.5→89.2), not better. gqa
  fullqk_rec=+0.72 (negligible). Both below forget_min=1.0 → n_valid=0 → COMPLEMENT by default.
- **The confound:** post-hoc partial weight surgery on a COHERENT fine-tune breaks coherence — "recovery"
  (ppl_ft − ppl_surg) can be NEGATIVE because the q/k changes partially compensate for forgetting driven
  elsewhere; ripping them out loses that compensation. So "remove ΔW → undo forgetting" does not hold for
  q/k on these fine-tunes.
- **The finding (real, not an artifact):** VL fine-tuning's general-ppl forgetting is NOT located in
  (removable from) the attention q/k weights — it lives in the complement (v/o/mlp/embeddings) and/or is
  a coherent whole-model property. The load-bearing invariant core (q/k U_unt) is therefore not the
  forgetting locus; protecting it would not prevent this forgetting.
- **Prediction update (still pre-unblind on the 24-ft confirmation):** now STRONGLY toward
  COMPLEMENT-LOCUS / "q/k is not the forgetting locus" (was weakly so). What would still surprise me: a
  subset of the 24 ft with positive rec_full_qk where U_unt captures it disproportionately (heterogeneity).
- **Methodological note for the result:** the pre-registered decision rule handles this (VOID/complement),
  but the honest framing is that the post-hoc gate shows forgetting is not in removable q/k weight-space;
  the cleaner training-time test (fine-tune WITH U_unt protected) remains formally unrun — and per the
  pre-registered gate logic, the post-hoc null gates AGAINST investing in it.
- Decision: complete the pre-registered 24-ft confirmation (cheap, ~90 min, full picture + heterogeneity),
  then report honestly incl. the confound. Open: the 24-ft run.

## 2026-06-19 — RETRACTION: the sdpa speedup gave WRONG forwards (the probe finding is void)
- The perf fix `attn_implementation="sdpa"` (commit c8a334b) is **incorrect for PaliGemma-1**. Caught at
  the full-run preflight: base blank-image ppl = **36.83** under sdpa vs **22.426** under eager (and
  FUNC's 22.43); MMLU also shifted (24.56 vs 22.81). PaliGemma's prefix-LM attention is bidirectional
  over the image+prefix and causal over the suffix; sdpa mishandles that 4D mask → wrong logits → wrong
  ppl. Eager is the FUNC-validated reference.
- **Therefore the probe's COMPLEMENT-LOCUS finding and the "fullqk_rec = −21.66 coherence confound" are
  RETRACTED** — they were computed on sdpa (wrong) forwards. The qualitative confound claim may or may
  not survive on correct forwards; it must be re-measured under eager. The pre-unblind prediction reverts
  to the original (weak complement-locus), NOT the sdpa-strengthened version.
- Reverted to `attn_implementation="eager"` (correct). The smoke (eager, ~16 min / 3 ft incl. surgery)
  implies eager ≈ ~2s/forward, so the first 24-ft timeout (7 ft in 7h) was most likely a transient
  (HF throttle / hung download), not eager cost. **Next: an eager timing probe to measure definitively
  before the full run; if eager is ~2s/forward, reduce surgery windows so the forward budget fits.**
- Lesson banked: validate a perf/impl change against the FUNC-anchored base number (base_ppl ≈ 22.4)
  in preflight BEFORE trusting any downstream contrast. The preflight caught it — process working.

## 2026-06-19 — eager probe: eager is FAST (the sdpa detour was a red herring)
- Eager timing: **decoder+gram 98s | full-load 1s | ppl(40w) 3s** — eager ppl is identical to sdpa (3s);
  eager is NOT slow. Preflight under eager: MMLU 22.81 (= eager reference), base_ppl 20.8@60w (|d|1.6<tol,
  the new gate PASSES). So the first 24-ft timeout (7 ft in 7h, ~58 min between ft) was a **download
  transient** (HF throttle / hung fetch), not attention cost. Eager is both correct and fast.
- Consequence: the full 120-window 24-ft run is feasible under eager (~85 min projected: Pass 1 24×~101s
  + capped surgery). No window reduction needed. The download-transient risk remains — budget generously.
- Open: let the eager probe finish (surgeries vqav2) to read the CORRECT eager fullqk_rec — decides
  whether the coherence-confound (negative fullqk_rec) is real or was an sdpa artifact — then launch the
  full eager 24-ft confirmation.

## 2026-06-19 — eager probe surgery: the sdpa "Frankenstein" was an artifact; q/k carries ~0 forgetting
- Eager (correct) vqav2: ft_ppl=59.19, **fullqk_rec = +0.84** (sdpa had −21.66). So the negative
  "coherence confound" was an sdpa artifact. Under correct forwards, removing ALL of vqav2's q/k ΔW
  recovers only **+0.84 ppl out of its ~+37 whole-model forgetting** — q/k is roughly neutral, carrying
  essentially none of the general-ppl forgetting. U_unt rec = −0.01 (rem 0.002), rand rec = +0.16.
- Reading: the forgetting is in the COMPLEMENT of q/k (v/o/mlp/embeddings). The load-bearing q/k
  invariant core is preserved-and-load-bearing yet is NOT where VL fine-tuning loses general competence.
  +0.84 < forget_min=1.0 → vqav2 is VOID; if this holds across the cloud the verdict is COMPLEMENT-LOCUS.
- This is the original (pre-sdpa) prediction landing, for a cleaner reason than the retracted confound.
- Launch the full eager 24-ft confirmation (pre-registered forget_min=1.0, k=32/128, 120w, cap 12) to
  confirm across all 24 + check heterogeneity. rep["surgery"] will hold per-ft rec_full_qk for the full
  picture even if n_valid=0 (COMPLEMENT-default).

## 2026-06-19 — PREDICTION (logged BEFORE unblinding the full run)
- I lean **weakly toward COMPLEMENT-LOCUS** (low confidence, ~55/45). Reasoning: the smoke's U_unt
  recovery was tiny (~0.01–0.02 ppl) even relative to the already-small q/k-attributable forgetting
  (full-qk recovery ~+1 of +43 whole-model), suggesting q/k — and within it U_unt — is not where the
  bulk of forgetting lives. The forgetting looks concentrated outside q/k (v/o/mlp) and/or in the
  complement. BUT the smoke is 8 windows / 3 layers (noisy), so this is a weak prior.
- **What would flip me to CORE-LOCUS:** at k=128, 120 windows, U_unt recovery-per-removal-fraction
  paired lower-CI > 0 vs BOTH nulls AND U_unt captures ≥1.5× the recoverable-forgetting fraction —
  i.e. removing the tiny U_unt slice recovers as much base ppl as removing a much larger random slice.
- Either result is mission-relevant: CORE-LOCUS → an invariant-core-protected anti-forgetting method;
  COMPLEMENT-LOCUS → forgetting is localized away from the load-bearing core (and the q/k-attributable
  share of general-ppl forgetting is itself small — a substantive fact about WHERE VL fine-tuning forgets).
- Open: the full 24-ft run.
