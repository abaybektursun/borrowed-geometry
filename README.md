# ntm-frozen-gemma

> **The repo name is historical.** This repo began as the *borrowed-geometry / NTM-on-frozen-Gemma*
> thesis (now in [`ntm/`](ntm/)). The **live work** is the **lineage** program below.

## Live — `studies/lineage/`: what fine-tuning preserves vs rewrites

For an expensively pretrained model X and a fine-tune Y of X: **what is preserved, what is rewritten,
what is genuinely new** — in service of principled *reuse* of pretrained weights and the *mechanism* of
change. Interpretability-led, control-trinity-disciplined (effects vs nulls, never vs zero; every figure
backs a number + CI + null).

**Start here → [`studies/lineage/README.md`](studies/lineage/README.md)** (program map + verdict ledger + frontier).

**State (2026-06-23): both studies run end-to-end.** Headline — *the measure is not the mechanism*:
the cheap energy/variance-ranked instruments (features, geometry, output-KL) read "preserved" while a
behavioural capability is gone; the loss is a full-rank, direction-specific weight rewrite they cannot
see; and the deleted capability is **latent and cheaply re-learnable from the pretrained substrate** (a
*recoverability* axis) — and **FAIRSCRATCH (2026-06-23) shows that recoverability is *reachability*, not
just compute: given its own fair, blind-frozen recipe a scale-matched from-scratch decoder recovers
chance (sealed ΔS_A 0.64, 4× δ_eq), so W17's +0.64 survives its strongest control (`H_construction`).** But
*retention* is position-dependent in the lineage: after a **single** fine-tune the deletion is merely a
readout **re-pricing** (content recognition retained ~85% — REPRICE), whereas **by the deployed robot
policy the content recognition is genuinely erased** (cloze at the floor too, not just the letter
readout — PCR, 2026-06-19) — a single-hop-vs-deployed dissociation. **That deployed "erasure" is NOT
knowledge-specific, though: the same own-embed readout floors a no-stored-fact READING task too
(read-from-passage / RFP, 2026-06-21 — base 99.6%, π0 at the reader floor, π0.5 a weak partial), so
reading and recall die together; the deployed claim survives only as "no free-standing text ability
survives in the backbone-as-text-model", not "the knowledge specifically was erased".** Conceptual master:
[`studies/lineage/paligemma2/research/2026-05-31_conceptual_lessons.md`](studies/lineage/paligemma2/research/2026-05-31_conceptual_lessons.md).

Two studies — **different Gemma generations; never diff across them:**

| study | model · **generation** | base → fine-tunes | layers |
|---|---|---|---|
| [`studies/lineage/paligemma2/`](studies/lineage/paligemma2/) | **PaliGemma 2** · Gemma-**2** | `google/gemma-2-2b` → `paligemma2-3b/10b-{pt,mix}-224` | **26** |
| [`studies/lineage/paligemma1-pi0/`](studies/lineage/paligemma1-pi0/) | **PaliGemma 1 → π0** · Gemma-**1** | `google/gemma-2b` → `paligemma-3b-pt-224` → `lerobot/pi0_base` | **18** |

> ⚠️ **Generation firewall.** `gemma-2-2b` (Gemma-2, 26L) and `gemma-2b` (Gemma-1, 18L) differ by one
> character and are a *different model generation*. Weight/feature diffs **across** the two studies are
> scientifically invalid (the code asserts `n_layers==26` vs `==18`).

## Code — `infra/`

One shared analysis library, not per-study packages. See **[`infra/README.md`](infra/README.md)** for the
per-module owner map (which modules are shared vs PaliGemma-2-only vs π-only).

- `infra/pg/` — analysis kernels (SVD, reuse estimators, weight-diff, stats) + per-study modules.
- `infra/aws_pg/` — the `pg` ephemeral-GPU launcher (`run|map|ps|kill|logs|collect`) + `jobs/`.
- `infra/modal_pg_*.py` — PaliGemma-2 Modal driver apps.

## Rules & provenance

- [`CLAUDE.md`](CLAUDE.md) — project rules (baseline discipline, commit specific files, own-worktree).
- Every reported number cites a freeze tag + commit SHA; reproduce by checking out that SHA. Renames at
  HEAD never touch a past freeze (its files are at their old paths at that SHA).

## Historical — `ntm/`

The completed **borrowed-geometry / NTM-on-frozen-Gemma** thesis: the former root README + experiment/
engineering plans live in [`ntm/`](ntm/). (Bulk `src/` `results/` `paper/` consolidation into `ntm/` is
pending — Tier-2.) Reproduce any frozen NTM number at its cited SHA.
