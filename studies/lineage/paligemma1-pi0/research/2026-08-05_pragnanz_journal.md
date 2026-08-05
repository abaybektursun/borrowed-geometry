# PRAGNANZ — execution journal (live; append-only)

Spec: `2026-08-05_pragnanz_program_spec.md` (executor authoritative copy, this directory).
Executor: Claude (Fable 5), autonomous per §0.1. `claimed-by: pragnanz-executor-fable-2026-08-05`
for every question in this program.

---

## 2026-08-05 · FREEZE BLOCK

### Mechanics
- Worktree `../ntm-frozen-gemma-pragnanz`, branch `science/pragnanz`.
- **FR-1 (branch base):** the spec says "from current `main`", but the reuse ledger requires the
  GESTALT code (`gestalt_{splat,corr,field}.py`, atlases hooks), which lives only on
  `science/gestalt`. Resolution: branch from `science/gestalt` (`4017f6a9`) + merge current
  `main` (`c1acca6d`, the ERLANGEN PR#108 merge) — the branch contains BOTH programs. Mechanical,
  disclosed.
- **Spec sha-compare (governance): PASS** — executor ≡ director copy, sha256
  `2b0ef3e5db2872be6b03e14d6c30acc11d0a70e37793d18f19f82c9a79c53948`.
- `.pgvenv` symlinked. S3 access verified this session (`AWS_PROFILE=fuelos`, GESTALT closeout).

### Consume-at-freeze verdicts (from artifacts, not memory)
- **(a) The §0.2 BRANCH IS RESOLVED IN WRITING, pre-compute:** per
  `2026-08-04_erlangen_result.md` (lines 112–141, merged from main): the repelled signal lives
  in the healthy **q_proj** half — gradient ratio **16.25** [0.001, 25.56] in, displacement
  **0.201** [0.080, 0.280] out; `k_proj` is an MQA numerical kernel (0.906 [0.395, 3.12],
  "contributed no signal"; the pooled 9.01× retired as a mixture statistic).
  → **Wing M proceeds IN FULL, q_proj-scoped throughout. M4/M5 are LIVE.**
  Honest tail carried: q_proj's gradient ratio has a wide lower tail (p5 ≈ 0.001) — per-matrix
  heterogeneity is real and M1's per-matrix seeds must respect it.
- **(b) CORE-PROVENANCE:** its §5 record governs; verdict (core INHERITED; C6b gemma-2b
  ablation +4.509 ppl vs +0.086 random, 52.6×) consumed as interpretation context; no
  CORE-PROVENANCE leg re-run.
- **(c) DOME claim-level read (M2 comparator):** REQUIRED at freeze — performed next and
  appended below before any M2 code is written; P6 reproduction gates it.

### Inherited execution lessons (GESTALT ops, binding here)
D7 `os._exit(0)` after final bank in every GPU job · lean GPU memory paths (CPU-resident banks,
subsample-only on device) · pipeline disk budget ~25 GB/unit or interleaved cleanup (D22) ·
`--args="--flag"` equals-form for lone flags · Monitor-tool watches (bash watchers get reaped) ·
bounded capacity-retry loops incl. g6e.{2,4,8}xlarge pools · per-point (never |LL|-relative) EM
gates, PCA-space Lloyd init (D10–D16) · N1: print every null's width before use (five-program
lesson, now a spec-named preflight).

### Coverage enumeration (every probe family × unit)
| wing | cell | status at freeze |
|---|---|---|
| R-ladder | PG1 × site(s per GESTALT validity) × rungs r0–r3 × K_D + half-K sensitivity | pending (MDE = PG1, one site) |
| R-ladder | ft-max × same | pending |
| R-ladder | π0 rung cells | **impossible** (no behavior to kill) — enumerated |
| R-corroboration | crosscoder co-occurrence shuffle, sign agreement | pending |
| R-restore | π0-reshell transport vs {none, matched-random} × battery + Δ_perception | pending (registered prediction: NULL; P7 treble-check any revival) |
| M1 | mean²/variance in-core vs matched-random, q_proj scope | pending (banked grads; else one 500-step instrumented run/destination) |
| M2 | DOME centered-cov top-eigenspace vs core, principal angles vs rotation null | pending (post claim-level read + P6) |
| M3 | deadlocked fraction of total gradient energy (census) | pending |
| M4 | 4 arms × 2 seeds steps-to-criterion (baseline / core-proj / rank-matched random / DOME-online) | pending (LIVE per branch; P4 anchor first) |
| M5 | LoRA {⊥, random, ∈} × 2 seeds | pending (cut order ahead of M4 density) |
| rider | deadlock-boundary probe | conditional (budget); census |

### Site-validity note binding the R-ladder (from the GESTALT post-critic result)
L14 has NO range under splat-family replacement (the whole family floors) — the R-ladder there
would be uninterpretable; L9 is the range-valid site for PG1 behavioral readouts. The MDE runs
at **L9, K_D=32, r=2** (GESTALT's frozen winners) + the half-K sensitivity rung (K=16).
ft-max's atlases exist at both sites (GESTALT Arm D banks).

### Registered priors (pre-unblind)
- Wing R: **weak lean H_arrangement-read** (from GESTALT's correlation; stated as weak).
- R-restore: **registered NULL** (walls moved too).
- Wing M: abstained on H_mean-cancel and H_same-object; H_filter-pays gated on the random arm.

Open: DOME claim-level read → offline gate → MDE.

---
