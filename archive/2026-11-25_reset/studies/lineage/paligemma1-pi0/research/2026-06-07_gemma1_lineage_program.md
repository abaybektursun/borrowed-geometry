# Gemma-1 lineage — the two-project program (index)

> **Read this first.** It says how many projects there are, why, the order to run them, and
> the conventions every project follows. Then open the project prereg you're executing.

## Mission tie-in (one paragraph)
The PaliGemma-2 (Gemma-2, 26L) battery established a **boundary theory** of fine-tuning reuse:
the capability a fine-tune installs is **high-rank, out-of-span, energy-invisible, and entangled
with the capability it deletes** — so cheap weight-space reuse is irreducible (W1, W11-A, W12,
W13, GraftLM, W14, W15). That theory is strong on **novel/surprising**; its thinnest gate is
**predictive** (does it hold out-of-sample, on systems it never saw?) and its open gate is
**practical** (which *real* reuse recipe preserves capability?). The Gemma-1 lineage —
`gemma-2b → PaliGemma-1 → π0 → π0.5` — is the **held-out test bed** for both. It is a single
substrate fine-tuned three times toward progressively distant tasks, with **varying recipes**,
on **real deployed systems**. Confirming the theory's predictions here is the cheapest path to
firming "predictive," and the recipe contrast is the closest the program gets to
"predictive + practical on a real system."

## How many projects? **Two.** The cut is the generation firewall.

| | **Project A — XGEN (Cross-Generation Seal)** | **Project B — VLAT (VLA Reasoning Trajectory)** |
|---|---|---|
| hop(s) | `gemma-2b → PaliGemma-1` | `PaliGemma-1 → π0 → π0.5` |
| generation vs PG2 | **cross**-generation (Gemma-1 18L vs Gemma-2 26L) | within-Gemma-1 (all 18L) |
| firewall rule | **compare VERDICTS, never numbers** | **numerical** within the chain; verdicts-only vs PG2 |
| question | does the boundary theory **replicate** on a different architecture? | does VLA fine-tuning **delete reasoning**, and does the **recipe** predict it? |
| primary gate | ① predictive (held-out generation-invariance) | ① predictive (cross-modality + recipe) + the closest to ③ |
| cost | ~2–4 GPU-h | ~moderate (no robot rollouts) |

They are genuinely distinct (different epistemics, different firewall status). Project B's π0 and
π0.5 arms are **not** split — they share one instrument and the π0.5 contrast *needs* the π0
measurement, so they are two phases of one project.

## Order
1. **XGEN first** — cheapest, cleanest, weights in hand; it firms "predictive" and de-risks B
   (if the deletion verdict doesn't even replicate cross-generation, reinterpret before B).
2. **VLAT second** — Phase 1 (retention trajectory) → Phase 2 (recipe prediction) → Phase 3
   (weight-space mechanism). VLAT Phase 1's PG1 datapoint **reuses XGEN's PG1 deletion measurement**.

## What NOT to do
Do **not** re-run the full PG2 battery here. The value is that these checkpoints let the theory
**predict**, not re-describe. Port only the load-bearing **verdicts**; predict outcomes; confirm
out-of-sample. Anything that only re-confirms a verdict we already hold (gate-2 hardening) is out
of scope.

## Shared conventions (both projects obey these — see each prereg's §A/§B/§C)
- **Organization (Req 1):** fixed directory + file-naming layout; commit *specific files only*
  (never `git add -A`); freeze tag = commit SHA at the prereg commit.
- **Artifacts & figures (Req 2):** every reported number lives in `results/<proj>/metrics.json`
  with run-id + S3 path + SHA; figures are weight-free-from-JSON (`<proj>_figures.py`), PNG+PDF,
  one-claim-one-figure with a provenance footer; an artifact registry maps figure/number →
  script + input hash + tag; everything committed alongside the result doc.
- **Journal (Req 3):** an append-only `<proj>_journal.md` (pi-lineage format: runbook DAG +
  live status table + dated entries with command, result-with-provenance, reasoning, decisions,
  surprises, infra lessons). Every number points to its artifact; never quote from prose.
- **Discovery/confirmation (Req per research-spec #5):** thresholds calibrated on a discovery half
  (or the `{base,PG1}` calibration set); the headline measured **once** on a **sealed** confirmation
  half/set under BH-FDR; the analyst tuning the pipeline never sees confirmation data. Each spec's §4.1.
- **Code provenance + reuse ledger (research-spec #13):** every cited signature / return-key /
  flag / alignment-key / NEW-vs-REUSED line is **verified against the tree at freeze, not transcribed**
  (each spec's §13); the load-bearing **NEW swap-back shell** has a weight-free dry-run gate before freeze.
- **Discipline:** generation firewall; recompute baselines (`scripts/compute_baselines.py`),
  never quote from prose; cite-verify every external claim; fail-loud (no try/except swallowing);
  ≥3 seeds where a number is stochastic, seed-instability = non-result, non-waivable BH-FDR,
  paired-bootstrap CIs; offline gate (full pipeline minus model-forward) before any GPU.

## Status
- **XGEN:** spec frozen `2026-06-07`. Not started.
- **VLAT:** spec frozen `2026-06-07`. Blocked on XGEN + the §0 π0.5-recipe verification.

Cross-links (all **on `main`**, verified commit b9d0366 — W15 is merged, no branch pin needed): PG2
verdicts to replicate live in `studies/lineage/paligemma2/research/2026-05-31_w11_behavioral_closure_result.md`
(`H_forget`), `.../2026-06-03_w14_result.md` (`H_distributed` + `H_subspace-privileged`), and
`.../2026-06-05_w15_result.md` (`I-RANK-TAIL × R-ANTI`, `f_perp=0.81`). Cite **labels only** (firewall).
