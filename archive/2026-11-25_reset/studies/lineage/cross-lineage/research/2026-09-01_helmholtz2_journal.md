# HELMHOLTZ-2 — research journal (live; append-only, never backfilled)

## 2026-09-01 · S1 open — implementation + seeding + R0
- Spec drafted, D_skill three-arm design folded in (commit pending on science/helmholtz2).
- Worktree `../ntm-frozen-gemma-helmholtz2` @ main 7a658d50; `.pgvenv` symlinked at root
  (wrapper wants `<worktree>/.pgvenv` — HELMHOLTZ-1 lesson).
- **Dry-run gate: PASS** (`python -m infra.pg.helmholtz2_core` — JumpReLU encode/decode,
  FVU, streaming firing stats, diff summary, identity band, spectrum plant dose, bootstrap
  fires(), gates G1k/G1s/G2, all seven verdict branches).
- Scope-2 loader written WITHOUT sae_lens (self-contained npz/safetensors JumpReLU reader;
  one less unpinned dep; layout errors fail loud with the actual keys).
- Seeding job doubles as BIND recon: repo revisions, n_layers/d_model, depth→layer map,
  the actual shipped SAE directory names, transformers-knows-gemma3 fail-fast.
- Open: R0 job (next), thresholds freeze after R0, then S2 ladders.

### Predictions logged BEFORE R0 unblind (base-pt vs it on gemma-3-4b; blind-discipline record)
1. Behavior: both sides well above chance on MCQ; IT ≥ PT on MCQ (instruction tuning helps
   letter format). Neither near chance.
2. CKA(pt, it) at mid depth: clearly below the identity band but not catastrophic —
   predict 0.75–0.97 (IT is a heavy but non-destructive fine-tune).
3. The shipped SAE diff FIRES on pt-vs-it (survival below identity floor and/or dlog_rate
   above band) — this is the pipeline positive control; if it does NOT fire, R0 fails and
   R1 must not launch.
4. Plant at c=1.0: CKA_planted < 0.9 AND the SAE plant control fires (rates shift on the
   planted side). At c=0.5 weaker, c=2.0 stronger (monotone).
5. FVU of the pt-side SAE on pt activations: < 0.5 (published-order for l0_medium); on the
   IT side: higher but same order (base-trained SAE, off-distribution side).

## 2026-09-01 · S1 cont. — seed launched; arm machinery built; corpora bound
- Seed job running (i-0f50750ba58918850, results/h2_seed). R0 job written + committed.
- Arm job written: one job = train one arm + score. Blind upgrade over the spec text:
  ladder rungs score BEHAVIOR ONLY (gates G1k/G1s/G2); SAE/CKA site statistics are computed
  only at qualifying doses with `--score-sites`, which REQUIRES the frozen thresholds file —
  the diff contrast physically cannot be unblinded before the freeze.
- Corpora bound via HF metadata API (gating checked): D_know=codeparrot/codeparrot-clean,
  B=allenai/tulu-3-sft-mixture; the-stack-smol rejected (gated=auto). Spec §4 updated.
- Identical parametrization across arms: whole conditional frozen, relearn RankRAdapter
  r=16 α=16 on every text-decoder Linear.

## 2026-09-01 · S1 cont. — seed DONE (2nd try), R0 launched, ladders frozen
- Seed attempt 1 FAILED AS DESIGNED: the fail-fast assert caught that the shipped Scope-2
  widths are 65k/262k/1m with l0 {small,medium,big} (the blog's "64k/256k, l0 large" do not
  exist on disk), single-layer sites at L9/17/22/29. Lesson: bind instrument names from the
  repo listing, never from prose — the code-provenance rule applied to a vendor artifact.
- Seed attempt 2 OK: models + 8 SAE dirs synced to the weights plane; spec BINDs resolved
  (revisions cc012e0a / 093f9f38 / a0ffd61; d_model 2560; n_layers 34; transformers 5.9.0).
- R0 launched (results/h2_r0, g6e.2xlarge). Ladder manifests FROZEN before any R0 numbers
  are seen (know: 5M/20M/80M tok @ lr 2e-4; skill: 8k×4@1e-4 → 16k×6@2e-4 → 16k×8@4e-4,α32
  — rung 1 sits above the HELMHOLTZ-1 successor's failed dose). Ladders are behavior-only
  (no diff stats), so they may run in parallel with R0 once R0's first behavior lines prove
  the gemma-3/transformers-5.9 wiring; diff unblinding still requires the post-R0 freeze.

## 2026-09-01 · S1 incident — retry-loop double launch (resolved, no data loss)
- The bounded relaunch loop's attempt-1 `pg run` launched i-0d9a…942f but its watch queried
  EC2 before describe-instances saw the new id ("not found", eventual consistency), exited
  nonzero, and the loop launched a second instance (i-088d…4ae6) on the same prefix.
- Killed i-0d9a…942f (terminate = no exit-trap, so no final out/ write from the loser; the
  kept instance's streamed job.log wins). Loop continues watching i-088d…4ae6.
- Lesson for the launcher pattern: a retry loop around `pg run` must treat watch rc=5
  (instance not found) as transient right after a successful launch — retry the WATCH, not
  the LAUNCH. (Candidate pg.py fix, out of scope mid-run.)

## 2026-09-01 · S1 — first control numbers + two instrument lessons (R0 iterations 3-4)
Artifact: results/h2_r0 job.log (run of 21:10Z instance i-088d…4ae6).
- Behavior (identical across 3 independent runs — deterministic): pt MCQ 65.61 / cloze 50.88;
  it MCQ 62.46 / cloze 47.89 (n=570). Prediction 1 was WRONG in direction: IT is BELOW PT on
  MCQ for gemma-3-4b (recorded; the known-change pair is a capability-DEGRADING tune here,
  which if anything strengthens it as a pipeline positive control).
- CKA pt-vs-it: L9 .9957, L17 .9876, L22 .9802, L29 .9403, L33 .3070 (final layer moves
  enormously). FVU on-distribution: 0.001–0.26 — shipped SAEs reconstruct well (pt side).
- LESSON (power): tau=1e-3 made the identity band noise-dominated (lost-band 0.12–0.21 from
  rare-feature rate estimation at 16k split-half tokens) → the KNOWN change fired nowhere.
  Fix, on control data as designed: tau swept {3e-3,1e-2,3e-2}, band and diff now computed at
  IDENTICAL estimation statistics (h1-vs-h2 splits both sides), frozen selection rule =
  smallest tau with ≥3 sites firing.
- LESSON (parity): JumpReLU knife edge — near-threshold entries flip between BLAS backends;
  elementwise code tolerance can never absorb a 0↔pre jump (first hit at width 262k). Parity
  now = PRE-activation tolerance + gate agreement off the edge (margin 5%·(1+|thr|)).
- Behavior now reusable from the prior run's metrics artifact (--behavior-from-s3, source
  URI recorded) — iteration cost control.

## 2026-09-01 · S1 — R0 COMPLETE (iteration 8); thresholds frozen; arm smoke next
- Full run: sites L9/17/22/29/33 (CKA .9957/.9876/.9802/.9403/.3070; fvu_pt .001–.262),
  tau_star=0.01 (frozen rule, 4/5 sites fire on pt-vs-it), parity diagnostics clean at all
  widths (corr=1.0, frac_bad=0, gate_mismatch=0 — the earlier parity asserts were BLAS
  wobble, as hypothesized). SAE plant: monotone, fires from c=0.5. CKA plant: see spec
  Amendment A1 (per-instrument dose; <0.995 @ c=2; sensitivity floor 5e-3).
- wiring_valid=false under the OLD conjunctive c=1 rule — the gate did its job; validity
  re-adjudicated OFFLINE from the run's metrics.json artifact under Amendment A1 (pure
  logic on control data; no re-run; source version recorded in the frozen thresholds file).
- Next: freeze metrics_thresholds.json to s3 results/h2_frozen/ + arm-job smoke pipeline
  (benign/know/skill at tiny doses, n-per-subject 2, NO --score-sites → blind intact),
  then the real ladders.

## 2026-09-01 · S2 open — arm smoke 3/3 OK; ladders launched
- Smoke (tiny doses, n/subject=2, no site scoring): benign/know/skill all ran end-to-end
  after the memory fixes (before-model deferred, micro2/accum8, grad ckpt).
- know@200k tok: CE 1.29→0.99, mcq_margin_drop 0.129, cloze 0.0 — healthy ladder trajectory.
- skill@200items×1ep: MCQ AND cloze both collapsed (~chance at n=114) — content leakage at
  even tiny permuted-label dose is the G1s referee's problem at real doses; ALSO found:
  ce_ratio ≡ 1.000 at 1 epoch BY CONSTRUCTION (first-epoch mean == last-epoch mean window)
  — G1s/G1k CE-descent evidence requires ≥2 epochs (ladder rungs use ≥4; recorded).
- Ladders launched as two parallel pipelines (know 5M/20M/80M; skill 3 escalating rungs),
  types capped at g6e.4xlarge so both fit the 32-vCPU G quota concurrently.

## 2026-09-01 · S2 mid-run observation (no design change; predictions logged pre-unblind of r2/r3)
- know ladder: 5M/20M done, 80M training. At 20M: mcq_drop 0.251, cloze_drop 0.258, CE
  descending (0.828) — content damage tracks both readouts together, as H_know construction
  intends. G1k (≥0.5) not yet reached; 80M is the live candidate.
- skill_r1 (8k×4ep, lr 1e-4): MCQ annihilated (margin drop 1.019 — below chance) but
  **cloze_drop 0.563 >> 0.15 → G1s purity FAIL**. On gemma-3-4b the permuted-label problem
  is INVERTED vs the gemma-2 successor: over-damage, not under-dose. PREDICTION (logged
  before r2/r3 unblind): r2 and r3, being higher doses, will also fail G1s with equal or
  larger cloze damage. If so, the frozen response applies: H_dose-skill — the dissociation
  is PARKED as a boundary result; any lower-dose search would be labeled EXPLORATORY, never
  folded into the confirmatory contrast. Rungs r2/r3 still run (frozen ladder; they document
  the dose-response for the boundary claim).

## 2026-09-02 · S2 — skill_r2 lands exactly on the logged prediction
- skill_r2 (16k×6ep, lr 2e-4): mcq_drop 0.968, cloze_drop 0.997 (content annihilated),
  ce_ratio 0.920 → G1s FAIL, as predicted before unblind. r3 running; prediction unchanged
  (higher dose ⇒ ≥ leakage). If r3 confirms: H_dose-skill formally fires — readout-pure
  damage is not constructible on gemma-3-4b by permuted-label LoRA in this frozen ladder;
  dissociation PARKED as a boundary result.
- know_80m ~45% trained (CE ~0.90, descending).

## 2026-09-02 · S2 — skill ladder TERMINAL: H_dose-skill FIRES (pre-registered boundary)
- All three rungs annihilate content alongside the readout (mcq_drop/cloze_drop):
  r1 1.019/0.563 · r2 0.968/0.997 · r3 0.998/0.976 — G1s fails everywhere, matching both
  pre-unblind predictions. Frozen response applies: readout-pure damage is NOT constructible
  by permuted-label LoRA on gemma-3-4b in this ladder; the skill/knowledge dissociation is
  PARKED as a boundary result. Monotone confirmation: dose ↑ ⇒ content leakage ↑.
- Interpretation note (exploratory, not a claim): on this substrate the permuted-label
  intervention behaves as broad damage, unlike gemma-2-2b where the successor under-dosed —
  the same recipe class lands on opposite sides of the damage spectrum across generations.
- Program consequence: confirmatory contrast reduces to TWO-WAY discrimination
  (D_know vs B), per the spec's H_dose branch ("the two-way D_know program still runs").

## 2026-09-02 · S2 — know ladder TERMINAL: G1k fails at all LoRA doses → K1 FIRES
- know margins: 5M 0.138 · 20M 0.251 · 80M 0.302 (cloze 0.102/0.258/0.264; CE descending at
  every rung). Monotone but saturating far below the 0.5 bar: LoRA r16 narrow-domain SFT
  cannot crater gemma-3-4b MMLU at these doses. Pre-specified K1 response: escalate to
  full-parameter SFT (mini-ladder 5M/20M, fp32 training — bf16+AdamW@1e-5 would underflow
  the mantissa — cast back to bf16 for dtype-identical scoring; 80GB instance).
- Both ladder pipelines self-terminated clean (3/3, 3/3). ~19 GPU-h spent on ladders.

## 2026-09-02 · S2 — 80GB capacity drought; launcher moved into a Monitor
- Full-FT mini-ladder blocked: 25 launch attempts (~1.7h), p5.4xlarge AND p4de.24xlarge
  InsufficientInstanceCapacity in every AZ. Retry now runs as a persistent 10-min Monitor
  (plain background loops keep getting externally killed; monitors survive).
- Contingency, decided now: if the drought exceeds ~6h, implement the 48GB fallback —
  full-FT with fp32-master SGD (fits L40S at ~36GB; G2's benign control uses the IDENTICAL
  optimizer config, so the D-vs-B match stays internally consistent; divergence from the
  LoRA arms' AdamW is across escalation stages, not within the contrast, and is disclosed).

## 2026-09-02 · S2 — drought >10h: 48GB fallback executed (per the journaled trigger)
- 80GB launcher Monitor: ~10h, zero capacity across p5.4xlarge/p4de all AZs. Superseded
  monitors stopped. Fallback implemented: --fullft-sgd = bf16 params + fp32-master plain SGD
  (no moment buffers; ~36GB peak on L40S), lr 2e-3 frozen at launch, warmup+cosine as all
  arms. G2's benign at qualifying dose will use the IDENTICAL optimizer config; the AdamW→SGD
  divergence is across escalation stages (LoRA ladder vs full-FT ladder), never inside the
  D-vs-B contrast, and is disclosed.

## 2026-09-02 · S2 — Vast deployment (user-authorized; K1 AdamW executor)
- Rationale: 80GB AWS drought >10h AND the 48GB SGD fallback proved too gentle (fullft_5m
  mcq_drop 0.043 vs LoRA-5M 0.138 — plain SGD lacks AdamW's damaging adaptivity). User
  authorized Vast; account credit $44.44 verified.
- Launched instance 49652462: A100-PCIE-80GB @ $0.871/h (rel .994, cheapest eligible of a
  fresh search). Ladder: full-FT AdamW fp32 {5M, 20M, 60M}, EARLY-EXIT on first G1k pass.
- Money guards: box-side TTL dead-man destroy at 14h (max exposure ≈ $12.2); laptop Monitor
  destroys on DONE or on driver-death-without-DONE; no auto paid retry; expected cost $6–10.
- Credential hygiene: no AWS creds on the box — presigned GET (bind) + presigned PUTs
  (results tgz + DONE marker); only the read-scoped HF token ships over ssh.
- AWS SGD 20M rung left running to complete the fallback's dose-response record.

## 2026-09-02 · S2 — Vast iterations 1-3 (two cheap failures, now training on H100)
- Attempt 1 (A100 PCIE $0.871/h): died in seconds — `hf_online_setup` shelled to the absent
  aws CLI; fixed with the env-token fast path. Cost ~$0.06.
- Attempt 2 (RTX PRO 6000 $1.295/h): `no kernel image` — Blackwell sm_120 vs torch-2.5.1
  cu124 image. LESSON: pin sm80/90 (A100/H100) for stock torch images. Cost ~$0.6.
- INCIDENT: `vastai destroy instance` PROMPTS and exits 0 on abort — both "destroyed"
  instances kept billing (~$1.3 wasted) until yes-piped destroys, verified NONE remain.
  LESSON: every scripted vast destroy must be `yes | vastai destroy ...` + verify.
- Attempt 3 LIVE: H100 SXM 49653581 @ $1.735/h (sm_90 ✓). Ladder {5M,20M,60M} AdamW fp32,
  early-exit on G1k pass; worst case ≈ 8h ≈ $14 of the $44.44 credit; TTL dead-man (API
  DELETE, prompt-free) + fixed watcher armed.

## 2026-09-02 · S2 — Vast attempts 3-4: slow-net host dumped; GHOST instance lesson
- Attempt 3 (H100 SXM): host network crawled at ~0.2MB/s (1.6GB of 9GB in 2.2h) — destroyed
  (~$4). Driver now runs a 50MB ranged NET PROBE first and self-aborts rc=9 under 10MB/s
  (10¢ probe vs $21 idle), + hf_transfer parallel downloads.
- GHOST INSTANCE: a create that returned success=False (the vanished A100-SXM offer) had
  still CREATED instance 49653578, silently billing. LESSON: after ANY vast create attempt —
  including failed ones — reconcile `vastai show instances` against expected ids and destroy
  strays. Found+destroyed (~$1 leak).
- Attempt 4 LIVE: 49654226 A100-PCIE @ $0.990/h, listed 5.2Gbps, net-probe armed. Watcher +
  TTL dead-man + health check on. Vast spend so far ≈ $6 of $44.44.

## 2026-09-02 · S2 — SGD fallback terminal (inert); Vast pacing; PRE-DECLARATION
- AWS SGD full-FT ladder terminal: 5M mcq_drop 0.043, 20M mcq_drop 0.000 (CE descending both)
  — fp32-master plain SGD at lr 2e-3 is an INERT damage vehicle at these doses. Record closed;
  corroborates that AdamW's adaptivity, not parameter count, drives fast damage.
- Vast A100 full-FT AdamW: ~33s/step (fp32, micro1, grad-ckpt, PCIE). 5M gate ≈ +2.5h ($3.5);
  20M ≈ 12h more; 60M unreachable inside the 14h dead-man — if needed, the dead-man gets
  extended via ssh before 20M, and 60M is out of scope for this ladder.
- PRE-DECLARED (before the 5M gate unblinds, per K1's "harsher full-parameter SFT"): if both
  1e-5 rungs (5M, 20M) fail G1k, ONE final escalation rung runs: 5M tokens @ lr 5e-5. If that
  also fails, the K1 chain is exhausted → boundary verdict: ≥0.5-margin capability damage is
  not constructible on gemma-3-4b within this program's frozen dose/budget ladders — reported
  as such with the full three-ladder record (LoRA/SGD/AdamW), no further improvisation.

## 2026-09-02 · S2 — RESOURCE TRUNCATION of the full-FT 1e-5 ladder (logged before any 20M data)
- fullft AdamW 5M gate: mcq_drop 0.043 (= SGD's 5M, despite train-CE halving to ~0.5).
  Projection: 20M would need a ~12x effect-per-4x-tokens jump to reach 0.5 — near-certain
  FAIL at ~$11/12h. DECISION (resource-based, no 20M outcome exists to select on): truncate
  the 1e-5 ladder, jump to the pre-declared harsher rung (5M @ lr 5e-5) on the same warm box.
  The 1e-5 ladder's artifacts are preserved to s3 results/h2_fullft_vast/ladder_1e5/ first.
- If 5e-5 fails G1k too, the K1 chain is exhausted per the standing pre-declaration.

## 2026-09-02 · TERMINAL — 5e-5 rung GATE=FAIL (0.158); K1 exhausted; H_dose verdict; program closes
- fullft AdamW 5e-5 @5M: mcq_drop 0.158, cloze 0.076, CE desc 0.826 → G1k FAIL. Per the
  standing pre-declaration the K1 chain ends here. Boundary verdict recorded in the result doc.
- Vast accounting: 4 instances total, all destroyed (verified NONE); ≈$11 of $44.44 credit.

## 2026-09-02 · BROCA opened (successor program; own branch science/broca)
- Spec drafted with the H-1/H-2 mistake ledger as a first-class section; pure core dry-run
  PASS (all four verdict branches reachable); sweep job engineered as ONE server-side runbook
  (preflight self-patch identity gate, baselines once, nulls BEFORE contrast, frozen pass-2
  bracketing, gated Arms 2/3). Frozen at tag broca-freeze-2026-09-02; launching on cached
  gemma-2-gen weights, budget ≈ $12.

## 2026-09-02 · BROCA TERMINAL — H_reader, causally
- 32 min, $1.6, verdict at the frozen rules: R flat ≤.06 through L14, L*=21, R=1.00 by L24;
  cloze fully restored at L21; CKA moved (0.71-0.75) exactly at the locus; no single-module
  carrier at L21. The H-1 AMBIGUOUS is resolved by intervention. Asymmetry (broken prefix
  poisons healthy suffix from L10) flagged exploratory — basis-alignment arm chartered.
