# ntm-frozen-gemma

> **The repo name is historical.** This repo began as the *borrowed-geometry / NTM-on-frozen-Gemma*
> thesis (now in [`ntm/`](ntm/)), then became the **lineage** program (May–Sept 2026, now archived in
> [`studies/lineage/`](studies/lineage/)). The **live work** is [`studies/vla-trace/`](studies/vla-trace/).

## Live — `studies/vla-trace/`: what robot fine-tuning writes into the language tower

One question, one open lineage, two cheap instruments. Does fine-tuning a vision-language model into a robot
policy leave readable traces in the language tower on plain-text prompts, and does the constant-format
robot data produce the strongest such trace (a test of the published overfitting mechanism)? Lineage:
Qwen3-4B-Instruct → Molmo2-ER → MolmoAct2 → per-embodiment policies, all Apache-2.0, all cached.
Instruments: Activation Difference Lens ([2510.13900](https://arxiv.org/abs/2510.13900)) and the Jacobian
lens ([2607.15495](https://arxiv.org/abs/2607.15495)). Brief, nulls, killing observation and rules:
[`studies/vla-trace/README.md`](studies/vla-trace/README.md).

## Historical — `studies/lineage/`: what fine-tuning preserves vs rewrites (archived 2026-09-04)

> Archived with no surviving claim; read
> [`studies/lineage/2026-09-04_DIRECTION_CLOSEOUT.md`](studies/lineage/2026-09-04_DIRECTION_CLOSEOUT.md)
> first. The description below is kept as it stood.


For an expensively pretrained model X and a fine-tune Y of X: **what is preserved, what is rewritten,
what is genuinely new** — in service of principled *reuse* of pretrained weights and the *mechanism* of
change. Interpretability-led, control-trinity-disciplined (effects vs nulls, never vs zero; every figure
backs a number + CI + null).

**Start here → [`studies/lineage/README.md`](studies/lineage/README.md)** (program map + verdict ledger + frontier).

**State (2026-07-02): both studies run end-to-end.** Headline — *the measure is not the mechanism*:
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
survives in the backbone-as-text-model", not "the knowledge specifically was erased".** **CTRLIFACE
(2026-07-01) asks the CONTROL counterpart — what the deployed π0.5 policy still READS from its backbone
*for control*: ablating the rank-k action-sensitivity subspace `S_action` from the backbone residual during
sealed LIBERO rollout craters robot success monotonically (0.95→0.30, k=1→128) beating an energy-matched
random null (RF≈1.0), but no small k floors control ⇒ the backbone read is **direction-specific yet
DISTRIBUTED — not a low-rank "control interface"** (`H_distributed`; diagnostic), and it is near-orthogonal
to + causally separable from the text subspace (ablating `S_text` preserves control).** Conceptual master:
[`studies/lineage/paligemma2/research/2026-05-31_conceptual_lessons.md`](studies/lineage/paligemma2/research/2026-05-31_conceptual_lessons.md).

**Mechanism of that recoverability — mapped, then deflated (2026-06-26 → 06-28; all three DIAGNOSTIC).**
Three successor studies asked *how* the latent capability is re-learned, and whether the route is cheap to
*predict* or *protect*. **LATMECH** localized re-acquisition to the decoder's **top-σ principal subspace**
(ablate it → re-entry craters to the from-scratch floor; energy/σ-matched-random removals recover) — but
the content-specific reading was confounded with generic principal removal. **RELAW** closed the
predictive-law hope — *measured on the Gemma-1 SAV fine-tune family* (PG1/`gemma-2b`, 18L; the
within-Gemma-2 law-fit (Arm-2a) was **not** run, so this transfers to the Gemma-2 capability **by analogy
across the generation firewall**, not as a within-generation number): principal-subspace survival is a
near-perfect monotone image of weight-distance (corr −0.987), so **no robust cheap static weight read
predicts re-learnability** (n=15 FT units, low power) beyond *how big the fine-tune was*. And on Gemma-2,
protecting the top-σ subspace during fine-tuning does **not** insulate the capability (re-entry is robust
to gradient *perturbation*, fragile only to *ablation*). **TRAINSCAFFOLD** corrected what the
crater *means*: top-σ ablation also collapses recognition on **untouched** subjects to chance (24.1% vs
healthy 43.0; a matched-energy random removal stays above at 30.7) — it breaks the **general forward pass**
(general-criticality), so the re-entry floor is largely a broken-model side effect, **not** a
re-acquisition-specific scaffold. Net: the capability stays *latent and cheaply re-learnable*, but that
recoverability is **neither cheaply predictable a-priori nor a localized switch one can protect or
install** — the predictive∧novel∧practical bar stays uncleared. Map:
[`studies/lineage/RESEARCH_INDEX.md`](studies/lineage/RESEARCH_INDEX.md).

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

## Historical — `archive/2026-09-04/`

The pre-reset `CLAUDE.md` and the 16 auto-memory files, frozen. Kept so nothing is lost, not so it is read.

## Historical — `ntm/`

The completed **borrowed-geometry / NTM-on-frozen-Gemma** thesis: the former root README + experiment/
engineering plans live in [`ntm/`](ntm/). (Bulk `src/` `results/` `paper/` consolidation into `ntm/` is
pending — Tier-2.) Reproduce any frozen NTM number at its cited SHA.
