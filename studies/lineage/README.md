# Lineage — what is preserved and what changes when an expensively pretrained model is fine-tuned

This subtree holds a focused research thread: **given a model X that someone else paid heavily
to pretrain, and a fine-tune Y of X for a downstream task, what is preserved, what is rewritten,
and what is genuinely new?** The thread is interpretability-led but instrument-trinity-disciplined
(controls beat null, never zero; every claim has a CI; every figure backs a number + CI + null).

The end-game for the thread is twofold:
- **Reuse.** Which pieces of a pretrained model can be kept frozen (and reused as-is) vs which
  must be adapted? Where does adaptation actually live (weights, geometry, features, behaviour)?
  The answer informs cheap, principled fine-tuning recipes — and the choice between LoRA, full
  fine-tune, swap, or distillation.
- **Mechanism.** Of the parts that DO change, is the change *re-weighting of existing features*
  or the *installation of genuinely new features*? The two have different reuse implications and
  different downstream-risk profiles.

> 📑 **Single source of truth → [`RESEARCH_INDEX.md`](RESEARCH_INDEX.md)** — the program-level code
> registry (every A/W/E/N/XGEN/VLAT/GraftLM workstream + one-line verdict + authoritative doc), the
> headline result + confidence tiers, the **decision tree**, and the live open questions. Start there
> to navigate; the per-study READMEs below hold the detail.

## Per-model studies

| dir | model · **generation** · base (layers) | status | what it studies |
|---|---|---|---|
| [`paligemma2/`](paligemma2/) | **PaliGemma 2** · Gemma-**2** · `google/gemma-2-2b` (**26L**) → `paligemma2-3b/10b-{pt,mix}` | active | before/after of the Gemma 2 LM, the SigLIP vision tower, and the bridge — the headline result is that the vision tower is **translated** (re-pointed at language-addressable space, kept frozen-good as-is) while the LM is **re-written** (re-weighted, not augmented with new features). |
| [`paligemma1-pi0/`](paligemma1-pi0/) | **PaliGemma 1 → π0** · Gemma-**1** · `google/gemma-2b` (**18L**) → `paligemma-3b-pt-224` → `lerobot/pi0_base` | active (charter set; pre-reg pending) | **sequential fine-tuning as a weight-space trajectory** — does the 2nd rewrite compound on or overwrite the 1st; does the PaliGemma-2 single-hop mechanism (vision preserved / LM rewritten; gain-enrichment-dominated; KL≠capability) persist / flip / migrate across a modality-shifting hop. |

> ⚠️ **Generation firewall.** `paligemma2/` is Gemma-**2** (`gemma-2-2b`, 26L); `paligemma1-pi0/` is
> Gemma-**1** (`gemma-2b`, 18L) — a *different model generation*. The two HF ids differ by one character.
> **Never diff weights/features across the two studies** (the code asserts `n_layers==26` vs `==18`).

## Common discipline (inherited from `paligemma2/research/2026-05-26_paligemma_before_after_interp_spec.md`)

- **Strong inference.** Pre-register hypotheses + falsification table; report whichever way the
  result lands (no spin).
- **Control trinity.** Positive control + null/seed-diff + identity null. Effect sizes vs the
  null floors, never vs zero.
- **Discovery↔confirmation firewall.** A sha1-bucketed held-out half is used as the sealed
  confirmation set; cross-checks run there, not in-sample.
- **Provenance.** Every number reported with a freeze tag + commit SHA + UTC timestamp.
- **No SAE-as-oracle.** Frozen pre-trained SAEs (e.g. Gemma Scope) are LENSES, not adjudicators —
  any structurally-new feature is invisible to a frozen text-SAE. The thread therefore TRAINS
  its own instruments (Delta-Crosscoder, Diff-SAE) when the question is "new vs re-weighted".

## How studies are organized

Each per-model study folder contains research artifacts only (`research/` for docs + preregs +
results + critic, `figures/` for the figure suite, LFS-tracked). The code lives where Python
wants it (`infra/pg/`, `infra/modal_pg_*.py`, `infra/aws_pg/`) — each study's `README.md` indexes
the relevant code paths and reproduction commands.
