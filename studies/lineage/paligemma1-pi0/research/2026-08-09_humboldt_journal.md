# HUMBOLDT — execution journal

Spec: `2026-08-09_humboldt_program_spec.md` (worktree copy is authoritative, §0.2.2).
Worktree: `../ntm-frozen-gemma-humboldt`, branch `science/humboldt`.
Append-only. `date · what changed · why · what's open`. Never backfill.

---

## 2026-08-12T03:55Z · worktree + spec-fork diff (G0) · OPEN

- Created `../ntm-frozen-gemma-humboldt` on branch `science/humboldt` off `25e6cf5a`.
- Symlinked `infra/aws_pg/.pgvenv` → main worktree's (house rule `reference_pgvenv_per_worktree`).
- The spec was UNTRACKED in the main worktree, so it did not exist in this worktree. Copied it in,
  then ran the §0.2.2 fork-prevention diff against the director's copy: **identical** (byte-for-byte,
  `diff` exit 0) at 2026-08-12T03:55:48Z. G0 PASS.
- Open: reuse-ledger verification (§13), confound audit, implementation.

## 2026-08-12T04:05Z · reuse-ledger verification (§13, "grep, don't trust") · 2 MISMATCHES

Verified every §13 row against the tree. Results:

| Ledger row | Expected | Found | Verdict |
|---|---|---|---|
| Consensus-Gram + null machinery | `infra/aws_pg/jobs/invariant_core.py` (in `-dashboards`) | present on `main` AND in this worktree (not only `-dashboards`) | REUSED, path corrected |
| FUNC ablation forward + anchor | `infra/aws_pg/jobs/invariant_core_func.py` + result md | both present; artifact `studies/lineage/paligemma1-pi0/results/invcore_func/invariant_core_func.json` tracked in git | REUSED |
| `bootstrap_S_ci` | `infra/pg/battery_tasks.py:61` | present at line 61 — but its signature is `(config_scores, floor_scores, ceiling_scores, n_boot, seed)` and it estimates the **normalised S = (config−floor)/(ceiling−floor)**, NOT a mean + CI | **MISMATCH** (see below) |
| Few-shot text tasks (B3) | `infra/pg/battery_tasks.py` scorers | `battery_tasks.TASKS` are ALL multimodal (coco-cap, refcoco, textvqa, spatial). There is no text-side task there. | **MISMATCH** (see below) |
| π0 re-shell recipe | `infra/pg/lacuna_*.py` on `main` | NOT on `main`; they live on branch `science/lacuna` (`infra/pg/lacuna_shell.py`, `lacuna_core.py`) | path corrected; both checked into this worktree |
| ERLANGEN gradient banks (A2 sub-arm) | S3 `pg-lineage` | `results/erlangen_*` prefixes exist; reach test deferred to the A2 job's ≤1h budget | pending, pivot pre-specified |
| Eager/BOS/base_ppl gates | FUNC + house references | `invariant_core_func.py` uses `attn_implementation="eager"`; base_ppl anchor recomputed from the FUNC artifact at G3 | REUSED |

**Ledger correction 1 — `bootstrap_S_ci` does not fit.** §2.3 asks for "mean + bootstrap 95% CI";
`bootstrap_S_ci` computes a three-arm normalised score with floor/ceiling arms that HUMBOLDT does
not have. Pivot: implement `mean_ci` (percentile bootstrap of the mean, seeded) in
`infra/pg/humboldt_core.py`. It is ~8 lines; forcing the S-estimator would be a wrong-instrument bug.

**Ledger correction 2 — B3's task list must come from `text_eval.py`, not `battery_tasks.py`.**
The house's text side is `infra/pg/text_eval.py` (MMLU 5-shot letter-logit + cloze, WMDP
letter-logit, wikitext ppl). Frozen B3 task list (reuse, not build): **MMLU (`cais/mmlu`, all),
WMDP-bio, WMDP-cyber** — three standard few-shot multiple-choice tasks sharing `text_eval._q_block`
as the prompt builder, so the 0/1/4/16-shot contrast is exactly "same query block, longer prefix".
WMDP ships only a `test` split, so its k exemplars are the first k rows of that split and those rows
are excluded from the query set (recorded in the manifest).

## 2026-08-12T04:20Z · confound audit (pre-freeze; §0.2 "fix, re-run the gate, journal") · 5 FIXES

Found while implementing. All fixed BEFORE freeze, so they are spec amendments, not post-freeze
edits. Each is a deviation from the literal spec text; the spec's own §13 instruction ("verify
against the tree") and §1 instrument kill-table are what surfaced them.

**C1 — cross-type principal angles: 21 pairs → 15 pairs.** §3/A1 asks for "all-pairs cross-type
principal angles within each layer (21 type-pairs)". C(7,2)=21 assumes all 7 types share an ambient
space. They do not: `down_proj`'s input space is the MLP hidden space (n=16384); the other six are
n=2048. Principal angles between subspaces of different ambient dimension are undefined. Recording
15 pairs (the n=2048 types) and a `down_excluded_from_angles` note in the coverage table.
Further, the six n=2048 types do not all live in the *same* ℝ²⁰⁴⁸: q/k/v read the post-input-LN
residual, gate/up read the post-post-attn-LN residual, o reads the attention-head output. Angles are
computable but semantically cross-space; every such cell carries `cross_space=true`. Only the 5
same-site pairs (q-k, q-v, k-v, gate-up, and the empty o group) are `cross_space=false`.

**C2 — Phase B projector site must match the bank's own space.** §3/Phase B says record e_U "for
every bank U in the battery" at the pre-q/k residual. A `gate_proj` bank is defined in the
post-post-attn-LN space and an `o_proj` bank in the attention-output space; projecting them onto the
pre-q/k tensor measures a space mismatch, not addressing. Fix: e_U is recorded at each bank's
**native site** — `q_proj` input for q/k/v banks (this IS the FUNC ablation site, so G3 is unchanged),
`gate_proj` input for gate/up banks, `o_proj` input for o banks. `down` excluded from Phase B per
§2.1. Every atlas row carries `site` explicitly.

**C3 — fp16 ΔW scratch is not precise enough to define the banks.** The cached
`results/invcore_full2/out/scratch/` holds ΔW as **fp16** (6 types × 18 layers × 24 ft, complete;
`down_proj` absent). fp16 relative error ≈ 5e-4; G's mean eigenvalue is trace/n = 24/2048 = 1.17e-2,
so the quantisation perturbation of an eigenvalue is ~1e-5 — the SAME ORDER as the bottom-k
eigenvalues themselves (q_proj L0 bottom-8 mean = 9.25e-6, read from the artifact). Building
`core32` from fp16 scratch risks banking quantisation noise. Fix: A1 recomputes the consensus Gram
in **fp64, streaming** directly from the loaded fp32 checkpoints (never through fp16), for all 7
types including `down_proj`. The fp16 scratch is still used — for the G2 bit-determinism gate, which
is defined against the cached artifact that was itself computed from that scratch.

**C4 — G2 needs two halves.** With C3, a fp64 recompute is NOT bit-identical to the cached
(fp16-derived) `real_bottom_k`, so G2 as literally written would fail for the wrong reason. Split:
- **G2a (the spec's gate, unchanged):** recompute q_proj bottom-k eigenvalues from the cached fp16
  scratch with `invariant_core._bottom_topk_eigs` → must be **bit-identical** to
  `invcore_full2/out/invariant_core.json`'s `real_bottom_k`. This is the pipeline-fidelity check.
- **G2b (new, the precision audit):** report fp16-scratch vs fp64-recompute on q_proj — bottom-32
  principal angles and bottom-k eigenvalue relative deltas — in `gates.json`. It has no pass/fail
  threshold; it is the evidence that C3 was necessary or not. Banks shipped in the atlas are fp64.

**C5 — `bottomσ32` is ill-posed for rank-deficient types.** `k_proj`/`v_proj` are 256×2048 and
`down_proj` is 2048×16384, so the base weight has an exact kernel of 1792 / 1792 / 14336 dims. The
literal "bottom-32 right-singular subspace" would be an arbitrary LAPACK basis of that kernel, which
is not a "small weights" column — it is a zero-weights column, and it makes the twin
uninterpretable. Fix: `bottomσ32` = the 32 smallest-σ vectors of the **economy** right-singular
basis (min(m,n) vectors), i.e. the smallest genuinely-used input directions. Every affected row
carries `bottomsigma_economy=true` and `n_sigma`/`n_kernel_dims`. §2.1's `mqa_kernel_caveat` flag is
extended from `k_proj` to `v_proj` (identical 256×2048 MQA shape — the ERLANGEN critic's argument
applies verbatim) and `down_proj` gets `rank_deficient=true`.

Open: implementation, weight-free dry-runs, freeze.
