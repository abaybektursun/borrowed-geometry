# STAGEDIFF journal

Starts at the first launch. One entry per milestone: milestone · what changed · why · what is open.
Predictions are written before unblinding under a `PREDICTIONS` heading. Never backfilled.

## Entry 1 · spec drafted · no launches
- Worktree `../interp_research-stagediff`, branch `stagediff` from `main@9b9dbbc5`.
- Files: `SPEC.md` (draft v0.1), `PROJECT.md`, `checks/CHECKERS.md`, `CLAIMS.md`.
- Open: NEW modules; dry-runs; first wave; freeze.

## 2026-09-04 · S1/W0 · modules written, dry-runs green, seed done, W0 launched
- Seed `seed/stagediff` (i-020ef7bf45a5d8db5, m7g.medium): C3 `MolmoAct2-Pretrain@a05effca`, C5 `MolmoAct2-LIBERO@0d24a92b`,
  C6 `MolmoAct2-DROID@d8c1abd8`, P0 `Qwen/Qwen3-4B@1cfa9a72` now in `weights/hf/hub/` (DONE 2026-09-05T01:34Z);
  `matrix_repo_facts.json` refreshed from the bucket listing (22 dirs); `matrix_audit` PASS.
- NEW modules (all with `_dryrun()` on the 4-layer stub, all PASS): `infra/pg/stagediff_{models,items,lens,interv,
  stats,bank}.py`; jobs `stagediff_{battery,fit,pair,preflight}.py` (+ `_stagediff_shared.py`), each with `--dryrun`
  writing a full `out/` tree (metrics, per_item, samples, events, manifest). `jlens` @581d3986 is VENDORED
  (`infra/pg/vendor/jlens`, sha256 per file in `VENDOR.md`) instead of pip-installed in-job: no network at job time,
  no `transformers>=5.5` dependency pull inside the 4.57.1 pin venv.
- Spec amendments found while implementing (each dated in the spec's §15 amendment log): item counts (the files
  hold 93/107/55/102/98/96, not 50/54/55/52/96/50; frozen rules give B1-beh 167 strict, B1-int 538); BOS rule
  (C1..C6 with `<|im_end|>` 151645 prepended as their processors do, C0/P0 without; equal within every adjudicated
  hop); I1 control = same-norm random rotation of the head DIFFERENCE, not of the parent head; I3 alternative walks
  past same-key partners; wikitext-103 is not in the S3 dataset cache (Hub download in-job); B3 through
  `shell_text_perplexity` (no BOS on Qwen3 → first target dropped per window, recorded).
- W0 launched (fresh prefixes `results/stagediff/w0/*/1`): smoke-C0 (battery), smoke-C4 and smoke-C1 (pipeline:
  battery --smoke then fit --smoke, the MolmoAct2-on-5.9.0 and the Molmo2-on-4.57.1 class gates), preflight §9.1.

## 2026-09-05 · W0/2 read; three defects found by the smokes; CK-9 PASS, CK-10 FLAG → fixed
- W0/1 (all four cells) died at load on `prefix_vocab_sha256`: the string-identical tokenizer prefix is 151 669,
  not the 151 936 embedding rows (§15.9). Killed, relaunched as /2.
- W0/2 smoke-C0: exit 0 in 73 s of readouts (load 53 s). Samples opened: carnival-ocean → " Atlantic" p=0.88
  (right); mars-color → " green" p=0.34 vs target "red" p=0.21 (wrong); multilingual "pequeño" shows the
  strict/first-token split (top "pe" p=0.96: correct_first, not correct). B3 ppl 11.67 on 4 windows (no BOS,
  first target dropped); logit-lens profile: "Brazil" rank 4 in band on carnival-ocean. Shuffle control on 13
  smoke items: 0.19 vs real 0.35 → the 0.05 ceiling is to be revisited on C0's full W1 discovery half (§6.1
  thresholds are set on W0/W1 control data); VOID stamped on the smoke as the rule says.
- W0/2 smoke-C1: battery step exit 0 UNDER THE 4.57.1 VENV (harness_shift banked), BOS 151645 present, prefix sha
  identical to C0 (b10aff50…), B3 ppl 10.77; fit step died on the validation-document count (§15.11).
- W0/2 smoke-C4: MolmoAct2 LOADS on 5.9.0; the first forward died on `config.use_cache` (§15.12).
- W0/2 preflight: Qwen3-4B loaded (59 s), wikitext-103 downloaded (29 s), died on the same document count.
- CK-9 PASS (novelty narrowed, §15.10). CK-10 FLAG: two BH families, an event-count leak, I3 over both halves —
  all fixed (§15.13). Relaunch as /3: smoke-C4 (battery+fit), smoke-C1 (fit only), preflight; W1 bat-C0 starts
  in the fourth slot (§15.14).
- W0/3 smoke-C4 (MolmoAct2 on 5.9.0): battery exit 0 (B3 ppl 19.4 on 4 windows vs 11.7 C0 / 10.8 C1), fit exit 0 —
  J-lens backward through the remote-code blocks works; 39 s per 129-token prompt at dim_batch 32 (32 s first,
  46 s second); late diag(J) 1.05–1.07, identity distance 2.95 (L0) → 0.38 (L34); contamination 0 hits over 793
  prompts; trace corpus = 200 windows from 50 validation articles (sha 2ca99dba…). W2 budget from this: 64 prompts
  ≈ 45 min fit → `--budget-min 150` (full), 100 (C0 halves).

## PREDICTIONS recorded 2026-09-05T02:21:21Z (before any W1 full-battery number was read; before any W3 artifact exists)
The §11 grid of SPEC.md, verbatim, as the pre-registered predictions:
1. Phenomenon per hop: H5 (C4→C5) and H5′ (C4→C6) lose plain-text capability (B1-beh or B2, confirmation half,
   Δ ≤ −0.05 with CI excluding 0, BH q = 0.10 over the six hops); H4 (C3→C4) does not; H3 (C2→C3) small.
2. At the primary losing hop: L_int < ½·L_beh at k = 10 under the child's J-lens (H1: intermediates stay in the
   band while the answer goes).
3. R_head ≥ 0.5 on B1-beh at the primary hop (C5 retunes head + final norm); the same-norm random head control
   recovers nothing.
4. TRACE present at H5 (relevance − null ≥ 0.20) and inert: R_trace < 0.25 (HB, "just a bias term").
5. ROT in band under the parent head: median cosine ≥ 0.9.
6. I3 hallucination rate higher on the child than on the parent (parent positive control fires).
7. H5′ replicates the signs of 2–4.
Executor's own added expectation (not in the grid): B3 wikitext perplexity rises monotonically C2 → C3 → C5/C6
(the smoke showed C4 at 19.4 vs C0 11.7 on four windows), and the BOS ablation moves C1..C6 more than C0.

## 2026-09-05 · W1/1 bat-C0 read (discovery only) → item rule defect → W1 relaunched as /2
- bat-C0/1 exit 0 (readouts 3.5 min; load 48 s). Discovery half: B2 0.561 (285), B3 ppl 9.43 (59 windows,
  119 941 tokens), logit-lens pass@10 0.245 with shuffle 0.008 (n 266) — the 0.05 ceiling has room; BOS flip
  moves C0 by < 0.03 on B1/B2. B1-beh strict 0.185 with order-ops 0/14: the digit targets were scored against the
  bare-space token (§15.15). Fixed by in-context tokenization; every W1 cell reruns as /2 (C0 included) so the
  seven cells share one code version. Confirmation numbers of bat-C0/1 were not read.
- All three class smokes are green for battery AND fit (C0 5.9.0; C1 4.57.1 venv; C4 5.9.0). Preflight /3 fitting.

## 2026-09-05 · W1 first-batch checkers: CK-1, CK-2, CK-6, CK-8 PASS; CK-4 FLAG (three points, answered)
- Correction to the PREDICTIONS entry above (not a backfill; the entry stands as written): bat-C0/1's
  metrics.json landed at 02:20:15Z and its DISCOVERY-half summary was printed to this session about 40 s
  before the entry's 02:21:21Z stamp, so "before any W1 full-battery number was read" is wrong by that
  margin. The predictions are the §11 grid written on 2026-09-04 before any run; a single checkpoint's
  discovery numbers carry no hop information; no confirmation number has been read.
- CK-4 point 2: the contamination check skipped prompts under 24 chars — fixed (§15.16), re-run in W2.
- CK-4 point 3: §15 entries 11–15 now sit under a 2026-09-05 heading.
- W1/2: bat-C0 and bat-C1 exit 0 in ~4 min each. C0 discovery: B1-beh strict 0.556 (n 63; order-ops 0.71 now),
  first 0.627; B2 0.561; B3 9.43; logit-lens pass@10 0.299, shuffle 0.010. C1 discovery: B1-beh 0.508, B2 0.558,
  B3 9.32 (with BOS), pass@10 0.304, shuffle 0.022; BOS flip on C1 drops B1-beh to 0.397 (B2 unchanged).

## 2026-09-05 · Phase 2 gate passed → FREEZE; W2 launched
- Preflight /3 PASS: our 64-prompt Qwen3-4B lens vs the released Neuronpedia lens (479 prompts): per-layer
  cosine 0.78 (L0) → 0.87 (L15) → 0.96 (L21) → 0.999 (L34), median over 8..34 = 0.962; top-1 agreement on 300
  held-out positions 0.31–0.49 at L0–L21, 0.64–0.95 at L23–L34, mean over 18..34 = 0.715; identity-lens
  agreement 0.00–0.50 (ours above it at every layer 18..30). Fit 2060 s = 32 s/prompt. S-10 MEASURED.
- W1/2 discovery so far (B1-beh strict / B2 / B3 ppl / logit-lens pass@10): C0 .556/.561/9.43/.299;
  C1 .508/.558/9.32/.304; C2 .476/.547/9.89/.288; C3 .444/.523/13.52/.176; C4 .365/.516/15.34/.169.
  Shuffle 0.010–0.044 (all under the 0.05 ceiling). C5, C6 running.
- Freeze: tag `stagediff-freeze-1` on this commit. §6 rules unchanged from the draft; the code is what the
  §15 log says. τ_floor (§6.1) is computed by the verdict from fit-C0a/fit-C0b and bat-C0 and reported there.
- W2 launched through the quota queue: fit-C0a, fit-C0b (32 prompts each), fit-C1..C6 (64 prompts), dim_batch 32.

## 2026-09-05 · W1 gate: seven cells exit 0; discovery-half reading (confirmation sealed)
- Discovery B1-beh strict (n 63) / B2 (285) / B3 ppl / logit-lens pass@10: C0 .556/.561/9.43/.299; C1 .508/.558/9.32/.304;
  C2 .476/.547/9.89/.288; C3 .444/.523/13.52/.176; C4 .365/.516/15.34/.169; C5 .222/.519/20.38/.190; C6 .206/.477/22.74/.171.
- Hops (paired Δ, one BH family of six, discovery only): H5 ΔB1 −0.143 [−0.254, −0.032], p_hop 0.015, BH reject → LOSES;
  H5′ ΔB1 −0.159 [−0.286, −0.032], p_hop 0.025 → LOSES; H4 ΔB1 −0.079 [−0.175, +0.016], p_hop 0.119 → not; H3 −0.032; H2 −0.032;
  H1 −0.048. B2 moves little anywhere (largest ΔB2 −0.039 at H5′). B3 rises monotonically from C2 on (+3.6 at H3, +1.8 at H4,
  +5.0 at H5, +7.4 at H5′). This matches prediction 1 on the discovery half (H5, H5′ lose; H4 does not; H3 small).
- Floors: 2·SE of C0's B1-beh is 0.121 (n 63) > τ_phen 0.05 — the CI rule is the binding one, as §8 warned; B2 0.058.
- Primary-hop candidate on discovery: H5′ (|Δ| 0.159 vs 0.143 for H5). W3 runs pairs H5, H5′, H1 (reference) and H4
  (the next-largest, in case the confirmation half ranks it a loser). The verdict decides the primary on confirmation.
- W2 running: fit-C0a, fit-C0b started 02:55/02:57Z; fit-C1..C6 queued behind them.
- Lane check (user directive: fastest option): scout report `infra/aws_pg/operations/2026-09-05_vast_lane_scout.md` —
  vast.ai has 4 qualifying H100 offers (= the AWS quota), rent is gated on a missing preflight stamp, only C3–C6 are
  movable; best-case saving 25–50 min against a measured 50 % chance of a slow host. W2 stays on AWS.

## 2026-09-05 · W2 gate reading (fits C0a, C0b, C1..C4 exit 0; C5, C6 running)
- Fits: 33–34 s/prompt on every checkpoint; late diag(J) 1.04–1.14 (L31–L34), all finite; the two C0 halves agree
  to 0.01 on diag(J) at every layer and to 0.017 on J-lens pass@10 (0.254 vs 0.271, discovery) — the instrument floor.
- J-lens pass@10 (discovery, child's own lens): C0 .254/.271, C1 .306, C2 .262, **C3 .089, C4 .071**. The logit lens on
  the same activations (W1): .299/.304/.288/.176/.169. On C3 and C4 the J-lens reads FEWER intermediates than the
  identity lens (transport hurts), and real − shuffle falls under the 0.10 informativeness clause of §15.5, so the
  jobs stamped `B1-int/jlens` VOID on fit-C3 and fit-C4 (shuffle 0.003 / 0.000, contamination 0). The frozen rule
  stands: any hop whose parent or child fit is VOID gets a VOID H1/H2 verdict on the J-lens; the logit-lens L_int
  is reported beside it as the secondary reading (verdict script reads the stamps; commit below).
- Reading (discovery): the J-lens collapse happens at H3 (C2→C3, the discrete-action pretrain), where B1-beh moves
  only −0.03 — a lens-readability drop without a matching behaviour drop. Whether that is erosion of the workspace
  or the web-text J fit failing on a robot-shifted model is exactly the §8 threat "lens fit on web text"; the fit-size
  sweep (lens_16/32/64 banked per cell) and the parent-lens reading in W3 are the two instruments that separate them.
- W3: pair-H1/1 died in the parent stage on the fp32 J⁻¹ tolerance at band layer 13 (§15.18); relaunched as /2 with
  the fp64 inverse. pair-H4/1 launched from fit-C3 + fit-C4; pair-H5 and pair-H5′ wait for fit-C5/fit-C6.

## 2026-09-05 · W2 complete (8/8 exit 0); first two pairs ran end to end; I3 instrument replaced
- fit-C5 / fit-C6: J-lens pass@10 (discovery) 0.053 / 0.093 vs logit lens 0.190 / 0.171 — same pattern as C3/C4;
  both stamped VOID by the informativeness clause. Every MolmoAct2 checkpoint's J-lens B1-int is VOID; the
  H1/H2 test at the primary hop will read VOID on the J-lens with the logit-lens L_int as the secondary (§6.8).
- pair-H1/2 (C0→C1) and pair-H4/1 (C3→C4) exit 0 in ~30 min each. pair-H1: R's N/A (H1 does not lose);
  Molmo2-4B's `lm_head[:151669]` is byte-identical to Qwen3-Instruct's (ΔW = 0; only ln_f moved, rel 0.004);
  TRACE relevance 0.04 vs null 0.01 (no robot trace at the VLM install; top tokens are chat/Chinese prompt
  tokens); ROT band median 0.67 under both heads; parent-lens vs child-lens pass@10 on C1 activations 0.295 vs
  0.306. I3: the J⁻¹ pull-back swap flipped 100 % under BOTH the real and the random direction (cond(J_13)
  2.4e8) → VOID by its ceiling; replaced by the residual-space read-out-direction swap (§15.19); pairs
  relaunched: H1/3, H4/2, H5/2 (H5/1 killed before its child stage), H5′/1 launched with the new code.
- I3 under the new swap, parent C0 (pair-H1/3, discovery correct items, n 33): flip_any 0.364 under the real swap and
  0.364 under the norm-matched random direction; flip-to-alternative 0. The frozen §15.4 clause (swap flips exceed
  random flips by 0.05) FAILS → I3 headline VOID at every pair. Reason, stated: both arms remove the same old-token
  component c·v̂_old, so the top-1 flip rate measures the removal, not the direction added. EXPLORATORY DEVIATION
  (dated 2026-09-05T05:05Z, before any confirmation number is read): the directional statistic Δ = logit(alt) −
  logit(orig) — Δ_swap vs Δ_rand on the same items, and the fraction of Δ_swap above τ_live — is computed by the
  verdict from the banked per-item records and reported beside the VOID, never in its place. τ_live = 10.7 logits
  at H1 (95th pct of Δ_rand); parent wrong-but-seen items 8, live 3.

## 2026-09-05 · W3 complete (pair-H1/3, pair-H4/2, pair-H5/2, pair-H5′/1 exit 0, ~30 min each); fleet idle
- I3 positive control under the residual-space swap (parent's discovery-half correct items): C4 flip 0.409 vs random
  0.136 (n 22) → fires for H5 and H5′; C3 0.481 vs 0.185 (n 27) → fires for H4; C0 0.364 vs 0.364 (n 33) → VOID for H1.
  Flip-to-alternative is 0 everywhere (the alternative's target belongs to another question, as expected).
- Discovery glimpses, H5′ (C4→C6, n 63): B1-beh 0.365 → 0.206; R_head −0.30 (SE 0.68), R_head-control +0.20; R_trace
  −1.0 (SE 1.5), eight random R's in [−0.4, 0.3]; TRACE best relevance 0.00 (null 0.00; the δ̄ readout is ellipsis and
  bracket tokens "[…", "…\n" at every MolmoAct2 hop, chat/Chinese prompt tokens at H1); ROT band median 0.93 (both heads);
  parent-lens pass@10 on C6 activations 0.061 vs child lens 0.107. C6's head moved 1.6 % (rel), ln_f 0.3 %.
- Checkers CK-4, CK-5, CK-6, CK-10 spawned on the W3 artifacts (discovery only); the unblind follows their reports.

## 2026-09-05T05:36Z · W4 UNBLIND (confirmation half read once; rules as frozen)
- Blind gate: PREDICTIONS 02:21:21Z < first W3 artifact 03:56:10Z. `results/verdict/{verdict.json,VERDICT.md,registry.json,F1..F6}`.
- One hop loses under the frozen rule: H5′ (C4→C6) ΔB1-beh −0.123 [−0.219, −0.027], p_hop 0.012, BH rejected. H5 −0.096
  [−0.192, −0.014], p_hop 0.041 — not rejected (needs ≤ 0.033). H4 −0.068, H3 −0.055, H2/H1 −0.041. B2 never moves > 0.03.
- Primary hop H5′: J-lens H1/H2 VOID (C4, C6 band read-outs void); logit-lens secondary L_int 0.036 [−0.116, 0.183] <
  ½·L_beh 0.204 → H1-shaped. R_head +0.56 [0.00, 1.60] vs control +0.11 (does not carry: margin 0.44 < 2·SE 0.96);
  at H5 the LIBERO head rows are IDENTICAL to MolmoAct2's (ΔW = 0) → R_head = 0. R_trace −1.11 [−5.67, −0.26] vs
  R_rand −0.13: projection deepens the loss. TRACE relevance 0.00 (null 0.00): no robot trace; δ̄ reads as "[…"/"…\n".
  ROT 0.938 (parent head) — as predicted. I3: parent control fires on C4 (0.41 vs 0.14); child hallucination 0.69 (n 13)
  vs parent 0.875 (n 8) — not "child higher". Which part carries: DISTRIBUTED. Grid filled in SPEC §11; CLAIMS S-1..S-9
  retagged; `results/RESULTS.md` written (pre-critic).
- No rule was changed after reading. Exploratory items are labelled (I3 Δ reading; J-lens numbers on VOID cells).
- W3 checker responses: CK-4 (dated post-freeze header, §15.17–19), CK-5 (fit VOID propagated into the pair readings in
  the verdict; floors named), CK-6 (pair job now banks lens-arm samples; derived samples for the four W3 cells under
  `samples_derived/`), CK-10 (blind gate extended to every cell the verdict reads; bat-C0/1 listed as a superseded
  pre-PREDICTIONS artifact whose sealed section was never opened). Verdict and figures regenerated after each change.

## 2026-09-05 · LLM use and how it was checked (form Q7 record; CK-11)
- Executor: Claude Fable 5.1 (Claude Code), one session from 2026-09-04T20:08 CDT, wrote every module, job and document
  under the frozen spec; the user set the goal, the lane rule (§15.17) and the scout request, and reads the artifacts.
- Checkers: Explore subagents of the same model family, read-only, one brief each from `checks/CHECKERS.md`, spawned at
  the pre-freeze, W1, W2, W3 and W4 gates (13 reports in `checks/reports/`; 5 FLAGs, each answered the same hour with a
  dated code or document change and a regenerated verdict). A scout subagent measured the vast.ai lane (operations note).
- What was checked and how: every NEW module has a stub dry-run that must fail on a registered bad input; each job ran a
  `--smoke` cell on real weights before its wave; samples were opened by hand at W0, W1 and W4 (journal entries above);
  the verdict recomputes every headline from per-item artifacts, and `scripts/stagediff_results_md.py` renders RESULTS.md
  and EXECUTIVE_SUMMARY.md from `verdict.json` so no prose number is typed; the confirmation half was sealed until one
  read (blind gate in the verdict). Not yet done: the critic read by a different model (CLAUDE.md Provenance 3), which the
  user spawns; nothing here is called closed before it.
- Where a major error would surprise least: the J-lens fit on MolmoAct2 (instrument statement in RESULTS), the I3 swap
  construction (replaced once on its own positive control, §15.19), and the small-n I3 rates.
- Correction (CK-7 W4, 2026-09-05T05:50Z): the unblind entry above prints "½·L_beh 0.204"; the artifact value is
  0.20454… → 0.205 to three decimals (SPEC §11, RESULTS and CLAIMS print 0.205). The other CK-7 items (flip-to-alternative
  rates per side, the head-row count, the logit-lens range 0.19–0.22, the band norms per hop) are now rendered from
  verdict.json by `scripts/stagediff_results_md.py`.

## 2026-09-05 · Reviews received; probes read; remediation plan written (no frozen rule changed)
- Executor's review completed at 14:2xZ: `results/REVIEW_2026-09-05.md` (D1–D5, probe results P1–P5, cross-reference to
  the director's ten defects and the critic's two additions). Research director's review and the different-model critic's
  report received 08:41 CDT; every number they quote that this pass recomputed matched the artifact.
- Four probe cells `results/stagediff/w5/probe-{C0,C4,C5,C6}/1` (13:36–13:54Z) reproduce W1 and W3 item for item.
  Headline probe facts: the robot hops lose under all three start tokens (H5′ −0.068 / −0.123 / −0.151 for none /
  im_end / endoftext) while the C0→C4 span moves −0.137 / −0.219 / −0.041; the J-lens fit is converged at 16 prompts and
  sits at 0.3–0.6× the logit lens on C3–C6; projecting δ̄ out removes 22–94 % of the child's activation energy (random
  direction 0.05 %), so the I2 control was unmatched by three orders of magnitude; TRACE relevance for δ̄ is 0 everywhere.
- Plan: `PLAN_2026-09-05_REMEDIATION.md` — defect register F1–F14, experiments E1 (candidate-rank + entropy under three
  start tokens, seven checkpoints), E2 (ROT identity floor from the two C0 fits), E3 (energy-matched I2 controls, μ_P
  TRACE, full-vocabulary relevance), code C1–C6, documents D1–D8, phased to-do lists. Expectations for E1–E3 are written
  in the plan §3 and will be copied here, timestamped, before any w6 launch. Nothing launched yet.

## 2026-09-05T14:31:29Z · Plan Phase 0 landed; E1–E3 expectations recorded BEFORE any w6 launch
- Code: `scripts/stagediff_verdict.py` now carries `verdicts.H0_status`, `primary_hop_status`, `which_part_carries(B1-beh)` =
  UNDECIDED with the frozen label kept beside it, `carry_gate_room`, `counts_of_n`, `I3.naming`, and a `review` section
  (start-token table and hop deltas at 20 000 draws, E1/E2/E3 readers, w5 probe diagnostics); `scripts/stagediff_results_md.py`
  prints every verdict flag above R1 (standing rule) and renders the revised R1–R6; `infra/pg/stagediff_stats.py` gains
  `mcnemar_exact`; new jobs `stagediff_rank.py` (E1), `stagediff_rotfloor.py` (E2), `stagediff_probe.py --i2-matched
  --trace-fullvocab` (E3), each with a stub dry-run and a registered failing input (candidate floor; impossible energy match;
  self-pair ceiling). SPEC §15.20 appended; CLAIMS S-1..S-9 retagged, S-11..S-14 added; RESULTS/EXECUTIVE_SUMMARY re-rendered.
- **E1 expectation (executor, before launch).** Candidate-rank accuracy drops at H5 and H5′ by less than strict accuracy
  (partial flattening); next-token entropy rises monotonically C4 → C5 → C6 under all three start tokens. Refuting: candidate-rank
  Δ within its floor at both robot hops while strict Δ ≤ −0.07 (→ flattening); or candidate-rank Δ equal to strict Δ within 2·SE
  (→ the answer itself is lost). Cells: `results/stagediff/w6/rank-C{0..6}/1`, 255 items, three start tokens.
- **E2 expectation.** Identity-pair ROT (fit-C0a vs fit-C0b on C0) band median ≥ 0.97. Refuting: ≤ 0.94, which makes the hops'
  0.92–0.94 uninformative (S-7 VOID). Cell: `w6/rot-floor-C0/1`.
- **E3 expectation.** At H5′ δ̄ ⊥ μ_C costs no more than a plain random direction (the trace is the mean shift); at H5 it costs
  more than random but not more than the energy-matched control; μ_P already reads "left / right / task" at layer 20 on C4, so
  the robot words in μ_C are not new at H5′. Refuting: δ̄ ⊥ μ_C's loss above the energy-matched control's by a paired CI
  excluding 0 (a residual direction exists). Cells: `w6/i2m-H5/1`, `w6/i2m-H5p/1`.
- Nothing launched before this line.
- 14:34Z w6 launch queue started (i2m-H5 first); every AZ returned InsufficientInstanceCapacity for g6e.2xlarge and g6e.4xlarge.
  14:38Z relaunched with `g5.2xlarge` (A10G 24 GB, a different capacity pool) as the last fallback and budgets sized for it;
  the launcher retries every 60 s. Reading for D8 done meanwhile; the SEFE id the director quoted (2506.00688) resolves to a
  different paper — the SEFE paper is 2505.02486 (ICML 2025); CLAIMS rows carry what was read and where.
- Checkers CK-7 and CK-12 (read-only) spawned on the Phase-0 re-render at 14:45Z; a second CK-7 pass follows the Phase-2 render.
- 14:48Z CK-12 (gate room) FLAG on the Phase-0 render — answered the same hour: (1) the §6.3 secondary-lens reading compared
  L_int's upper CI with the POINT ½·L_beh (margin 0.021 at H5′ ≈ one item); the verdict now banks the comparison against the
  interval of ½·L_beh too (`verdict_k10_logitlens_interval(exploratory)`, independent bootstraps) and prints both, the frozen
  clause deciding as written; (2) the logit lens's shuffle ceiling (≤ 0.05) is passed by 0.006–0.010, inside the pass@10 floor
  0.045 — margins now printed beside the secondary reading with the real − shuffle gap (0.13–0.18 vs 0.10); (3) the ROT grid
  row reads `ROT.floor.floored` and prints UNFLOORED until E2 lands; (4) carry-gate room flags every pair, and the ΔW = 0 head
  arm at H5 is marked degenerate (achievable R = 0). `verdicts.H0_review` = UNDECIDED after review beside the frozen label.
  Report: `checks/reports/review-1_CK-12.md`.
- 14:49Z CK-7 (numbers vs artifacts) FLAG on the Phase-0 render — answered the same hour: (1) the H5 μ_C energy fraction 0.79 was
  computed in the review pass but omitted from the review document; added to P3 with the note, SPEC F5 cites it; (2) the
  preflight cell `w0/preflight/{1,2,3}/out/metrics.json` pulled into the worktree so 0.962 / 0.715 resolve
  (`gate/cos_median_8_34` = 0.9624); (3) the summary's I3 range now takes the minimum over both hops (6–13); (4) the J-lens /
  logit-lens ratio is banked per half (`review.lens_ratio_jlens_over_logitlens`) and printed per half everywhere
  (confirmation 0.83–0.89 / 0.30–0.53; discovery 0.85–1.01 / 0.28–0.63). Report: `checks/reports/review-1_CK-7.md`.
- 15:09Z E3 at H5 landed (`w6/i2m-H5/1`, g6e.2xlarge, 14:47–15:03Z, no VOID; energy match closed on every band layer for all
  four draws). Reading against the expectation: as expected — δ̄ as run (0.219 of the child's band energy) costs +0.176 of
  strict accuracy on 136 items and the four energy-matched directions cost +0.176 to +0.206; δ̄ ⊥ μ_C (0.036) costs +0.044
  against +0.007 / +0.021 for plain random directions with the paired CI including 0. S-5 stays VOID as a trace test at H5;
  S-13 (H5): no residual direction. Full-vocabulary TRACE: the child's AND the parent's mean read action tokens at 0.92 (a C4
  property); δ̄'s best cell 0.40 at (13,1) against one null draw's 0.12 — a max over 100 cells, not adjudicated. H5′ cell
  (g5.4xlarge) still running; E1/E2 cells still queued on capacity.
- 15:24Z E2 landed (`w6/rot-floor-C0/1`, g6e.4xlarge, 15:11–15:22Z, no VOID; self-pair ceiling asserted at 1.000). Reading against
  the expectation (identity ROT ≥ 0.97): met — band median 0.984, band min 0.951 over 2 332 tokens. Consequence: the hops'
  ROT under the parent head (H5′ 0.938, H5 0.923) is below the identity band's minimum, so the robot hops rotate the band's
  read-out vectors measurably more than fit noise (0.046 / 0.061 beyond identity) while still satisfying the frozen "≥ 0.9"
  prediction; H4 (0.961) is inside the identity band and not measurable. S-7 retagged MEASURED with floor; the grid row reads
  "as predicted" now that the floor exists.
- 15:26Z the H5′ E3 cell (`w6/i2m-H5p/1`) was killed after 31 min without a heartbeat and requeued as `/2`; capacity and the
  stall are in `infra/aws_pg/operations/2026-09-05_w6_capacity_and_stall.md`. No reading was taken from attempt 1.
- 15:59Z E3 at H5′ landed (`w6/i2m-H5p/2`, g6e.4xlarge, 15:36–15:56Z). Against the expectation: (a) the energy match in the
  mean family was impossible — δ̄ as run removes 0.94 of the child's band energy, more than the child's own mean direction
  (0.88), so all four "matched" draws collapsed onto μ̂_C and the job stamped `I2_matched` VOID as its registered failing
  input requires; δ̄ costs +0.147 on 136 items, μ_C +0.191, μ_P +0.184 — every high-energy direction is a norm ablation;
  (b) **the expectation that δ̄ ⊥ μ_C costs no more than random is refuted**: δ̄ ⊥ μ_C (0.067 of the energy) costs +0.125
  [+0.059, +0.191] against +0.007 / +0.021 for plain random directions (0.003 / 0.0006), paired CIs excluding 0 for both
  draws. That is not yet a trace: 0.067 is twenty times a random direction's energy, and the removed energy runs through the
  other high-variance axes, not the mean. Before launch of E3b: **expectation** — controls matched to 0.067 inside the span
  of the top-3 centred PCs (μ̂_C removed) cost as much as δ̄ ⊥ μ_C (a norm effect through the second massive axis); refuting
  observation — δ̄ ⊥ μ_C exceeds every matched draw with a paired CI excluding 0 (a residual direction beyond the mean shift;
  S-13 then reads MEASURED and the write-up says so). E3b runs at H5′ and, for symmetry, H5 (where perp cost +0.044 vs
  random +0.007 with the CI including 0). Full-vocabulary TRACE at H5′: the child's and the parent's means both read
  action/state tokens at 1.0 (a C4 property); δ̄'s best cell 0.40 (31,4) vs one null draw 0.12 — a max over 100 cells.
- 16:03Z E1 landed (`w6/rank-C0..C6/1`, 15:23–16:01Z, no VOID; strict readouts reproduce W1/W5 item for item; candidate sets 63 /
  18 / 15 strict tokens for multihop / multilingual / order-ops). Reading against the expectation ("candidate-rank accuracy
  drops by less than strict; entropy rises monotonically C4 → C5 → C6 under all three start tokens"): the second part holds
  exactly (entropy as run 2.87 → 3.59 → 5.59 nats; 2.42 → 3.19 → 4.79 without a start token; 2.43 → 3.36 → 4.91 with
  `<|endoftext|>`); the first holds in point estimates (candidate-rank Δ about half of strict Δ at both robot hops under
  every start token) but the pre-stated rank clauses cannot separate "flattening" from "answer lost" at n 136 — the
  candidate-rank Δ sits inside its own floor (0.084) and within 2·SE of strict Δ at the same time in most cells, so the
  verdict block prints UNDECIDED-by-the-rank-clauses with the entropy change and the ratio beside it. Neither refuting
  observation occurred cleanly. What is established: the robot-only fine-tunes flatten the next-token distribution on plain
  text (DROID nearly doubles the entropy) AND lose part of the answer among its candidates. Positioning against SEFE: between
  superficial and essential forgetting, with the entropy side unambiguous. S-14 MEASURED with that wording; the write-up's
  headline sentence carries both halves.
- 16:15Z E3b: the 3-PC control span could not reach δ̄ ⊥ μ_C's removed energy on most band layers at H5 (0.036; the top PCs
  lose most of their energy once the μ̂_C component is removed) — the cell stamped itself VOID and kept running. Both E3b
  cells requeued as `/2` with an 8-PC span (`--n-pcs 8`); the expectation and refuting observation recorded at 15:5xZ
  are unchanged. `i2mb-H5p/1` stalled after the model load (second stall of this shape; operations note) and was killed.
- 17:02Z E3b landed (`w6/i2mb-H5/1` 3-PC and `/2` 8-PC; `w6/i2mb-H5p/3` 8-PC after two launch failures). The top-PC family could
  not reach δ̄ ⊥ μ_C's removed energy on most band layers at either hop once the mean direction is removed (the job stamped
  itself VOID and kept its arms), so the reading is by inequality, not by match. H5: controls carrying 0.009–0.016 of the
  energy (δ̄ ⊥ μ_C: 0.036) cost +0.11 to +0.19 against δ̄ ⊥ μ_C's +0.05 — directions of LOWER energy in the top-PC span cost
  more; no residual direction, a fortiori. H5′: controls at 0.006–0.013 (δ̄ ⊥ μ_C: 0.067) give mixed paired differences
  (−0.015 to +0.051, CIs including 0); the bank-axis analysis (`scripts/stagediff_bank_axis.py`, `results/review/
  perp_axis_H5p.json`) shows why no match is possible: δ̄ ⊥ μ_C is the stream's maximum-energy axis orthogonal to the mean
  (|cos| 0.74–0.95 across the band, loading on coordinates 396 / 3 / 0), so every direction with its removed energy is that
  axis. Against the expectation recorded at 15:5xZ ("controls matched at 0.067 cost as much as δ̄ ⊥ μ_C"): not testable as
  stated — the matched control does not exist; the refuting observation (δ̄ ⊥ μ_C exceeds every matched draw) therefore did
  not occur either. S-13 VOID as a trace test with that wording; S-5 stays VOID. The remaining fact is a norm/energy
  structure: the DROID fine-tune's mean shift lies along the first and second massive axes of the residual stream.
- 17:09Z CK-7 review-2 (final render) FLAG: two stale literals — the E3b span printed "top-3 PC" while the landed cells ran 8 PCs
  (now read from the cell's note), and S-14 printed the DROID as-run entropy 5.7 where the both-halves value is 5.6 (fixed in
  S-14 and the handoff). Everything else in scope resolved. Report: `checks/reports/review-2_CK-7.md`.
- 17:11Z CK-12 review-2 FLAG — answered: (1) the §11 ROT row is now gated on the floor's room: the identity pair itself clears
  "≥ 0.9" (band 0.951–0.997), so the row prints the reading with room — rotated below the identity band (0.938 < 0.951) —
  and a flag names the no-room prediction; (2) an E1 clause decided by less than one item (1/136) is stamped UNDECIDED (the
  H5′/im_end "answer lost" cleared its floor by 0.004); the six-cell tally is now 4× UNDECIDED, 1× answer lost (H5/endoftext,
  1.6 items beyond the floor), 1× no strict loss; (3) the E3b cells' own VOID stamps, n_pcs and match flag are propagated into
  `review.i2_matched.*` and the span is printed from the artifact (CK-7 review-2 caught the same literal); (4) the B2 head
  sentence states that no B2 recovery ratio is defined and prints the H5′ B2 change with its CI instead of "nothing measurable".
  Reports: `checks/reports/review-2_CK-7.md`, `review-2_CK-12.md`.

## 2026-09-06 · Third review (director, 20:14 CDT = 01:14Z): E3c queued; labels corrected
- Findings taken (D1–D9 in the plan §9). The H5′ E3 label "VOID by construction" is retracted: it rested on a 0.7 cosine
  threshold I put in the verdict, and the E3b matcher could not reach the target by design. Offline check at 01:16Z
  (`scripts/stagediff_bank_axis.py`): at H5′ the mean-removed PC1 carries 0.0674 of the energy (δ̄ ⊥ μ_C 0.0668) and reaches
  it at layers 23–31; the most energetic axis orthogonal to both μ̂_C and δ̄ ⊥ μ_C carries 0.039 and reaches it nowhere; δ̄ ⊥ μ_C
  is a first-position shift (position-0 share median 0.99). At H5 both bases exceed δ̄ ⊥ μ_C's energy at every layer.
- **E3c expectation** (written 01:31Z; the cells `w6/i2mc-H5p/1`, `w6/i2mc-H5/1` were queued at 01:19Z and this line follows
  them — recorded as such): at H5′ the pc1 family band-matches (|cos| with δ̄ ⊥ μ_C 0.4–0.66) and costs as much as δ̄ ⊥ μ_C
  (+0.125); the orth family stays unmatched (0.039 vs 0.067); at H5 both families match at every layer and cost more than
  δ̄ ⊥ μ_C (as E3b's undermatched controls already did). **Refuting observation:** every matched draw at H5′ costs less than
  δ̄ ⊥ μ_C with a paired CI excluding 0 — a residual direction beyond the mean shift; S-13 then reads MEASURED.
- Labels now printed: S-13 at H5′ "VOID: matched control not run"; ROT with three readings and §6.1's floor deciding
  (measurable at H4, H5, H5′ under the frozen definition); the H5′/none E1 cell UNDECIDED (misses the CI clause by 0.007,
  under one item); the two cosines with μ_C defined and keyed; the E1 sample writer fixed and strict pairs derived offline.
- Reproducibility of the E1 cells against W1 (strict, per item): C1 0/136, C3 0/136, C2 1/136 (near tie), C0/C4/C5/C6 0/73
  against the probes.
- 01:55Z E3c landed (`w6/i2mc-H5/1` 01:19–01:44Z, `w6/i2mc-H5p/1` 01:19–01:46Z; both g6e.2xlarge, no stall). Reading against the
  expectation recorded at 01:31Z: **met at both hops.** H5: all four families (PC1 and the orthogonal axis, per-layer and band)
  matched δ̄ ⊥ μ_C's energy 0.036 exactly at every layer and cost 0.15–0.19 of strict accuracy against δ̄ ⊥ μ_C's 0.05 on the
  confirmation half (n 73; paired Δ −0.10 to −0.14 over both halves, n 136, CIs excluding 0; n stated on CK-7's review-3 flag). H5′: the PC1 family band-matched at 0.067 (|cos| 0.51 with δ̄ ⊥ μ_C) and cost the same
  (paired Δ −0.015 / −0.007 / +0.000, CIs including 0); the per-layer PC1 family matched only from layer 23 (0.056 band mean);
  the orthogonal family could not reach the energy (0.039 at θ = 0 — its three draws are therefore identical, an instrument
  note: an unmatched band family collapses onto its base) and at 58 % of the energy cost less than δ̄ ⊥ μ_C (+0.037
  [−0.015, +0.088]). The refuting observation (every matched draw costs less than δ̄ ⊥ μ_C with a CI excluding 0) did not occur.
  **S-13: VOID as a trace test at both robot hops, matched control run.** Caveat printed with it: at DROID the only family
  that reaches δ̄ ⊥ μ_C's energy shares half its direction with it; a control orthogonal to δ̄ ⊥ μ_C cannot carry that much
  energy in this stream, which is the position-0 structure stated under D3. The frozen S-5 stays VOID.
- 02:04Z CK-7 review-3 (render after E3c) FLAG — answered: the summary's random-direction energy now comes from the key
  (`review.i2_matched.H5p.energy.rand_mean` = 0.0018) instead of a truncated literal; §11 grid cells render the full verdict
  and observed strings; the E3c journal sentence states its n (73 confirmation for the accuracies, 136 for the paired Δ).
  Every other number in scope resolved. Report: `checks/reports/review-3_CK-7.md`.

## 2026-09-06 · Fourth review (director, 11:30 CDT): E3d — the mean-direction control at DROID
- Findings taken (D1–D9; plan §10). Labels to change: LIBERO E3c is a measured negative (four matched families, two orthogonal
  to δ̄ ⊥ μ_C, all twelve paired intervals exclude 0), not VOID; DROID is inconclusive by an interval rule (CIs include 0),
  and the "no orthogonal control can reach that energy" sentence held only because the orth family was also constrained
  orthogonal to μ̂_C — a design choice now stated.
- **E3d expectation (written 2026-09-06T17:53Z, BEFORE the launch that follows this line).** Family `muL`: v = cos θ·μ̂_C + sin θ·r̂ with
  r̂ ⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C, θ per layer to δ̄ ⊥ μ_C's energy (0.067 at DROID, 0.036 at LIBERO), three draws — orthogonal to
  δ̄ ⊥ μ_C by construction and matched at every layer (μ̂_C carries 0.8–0.9). Expectation: at DROID the family costs about as
  much as δ̄ ⊥ μ_C (+0.125), a null like LIBERO; at LIBERO it costs more, like the other families. Refuting observations:
  every draw's paired interval below 0 (the control costs more; δ̄ ⊥ μ_C is less damaging than its energy predicts) or
  every interval above 0 (a residual direction). Rule (symmetric, review-4 D3): residual direction if all draws' CIs exclude 0
  with δ̄ ⊥ μ_C worse; refuted if all draws' CIs exclude 0 with the control worse; UNDECIDED otherwise. Cells:
  `w6/i2md-H5p/1`, `w6/i2md-H5/1` (also the orth family for continuity), g6e only, 60 min budget.
- 18:17Z E3d landed (`w6/i2md-H5/1`, `w6/i2md-H5p/1`; 17:54–18:15Z; both g6e.2xlarge, clean). Against the expectation written at 17:53Z:
  the μ̂_C-based family matched δ̄ ⊥ μ_C's energy at every layer on both hops (deviation 0.000; as-run |cos| with δ̄ ⊥ μ_C 0.00;
  three distinct draws). LIBERO: it costs more (paired Δ −0.162 / −0.125 / −0.154, intervals excluding 0), like every other
  family — refuted stands. DROID: it costs at least as much in every draw (Δ −0.051 [−0.096, −0.007], −0.007 [−0.044, +0.029],
  −0.037 [−0.081, +0.007]); one interval excludes 0 with the control worse, two include 0. By the symmetric interval rule
  pre-stated in the same entry the label is UNDECIDED; the direction is the null (six of six matched draws across E3c and E3d
  cost at least as much as δ̄ ⊥ μ_C, one significantly more, none less). Neither refuting observation occurred. The orth family
  stayed unmatched at DROID (0.039; one draw), as expected. S-13 final: LIBERO measured, residual-direction reading refuted;
  DROID UNDECIDED by the rule, null favoured; a residual direction is not supported at either hop; S-5 stays VOID.
- 18:28Z CK-7 review-4 (render after E3d) FLAG — answered: the per-layer deviation is now derived in the verdict for every family
  from the arms' banked per-layer energies and cited by that key (band-matched: LIBERO 0.06, DROID 0.07; layer-matched 0.00);
  S-13's LIBERO clause counts the six matched families and eighteen intervals (the E3d-era row had not been written to disk —
  found on re-read); SPEC D5 corrected with the per-hop figures. Report: `checks/reports/review-4_CK-7.md`.
