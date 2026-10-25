# NEURONOFF — already-done audit (2026-10-25)

Answer first: **no intervention of any kind (ablation, steering, patching) has ever been run on a neuron of
Q4B, G4 or O7 in this repo.** Every prior measurement on these cells is observational: harvest activations,
blind-text probe scores, classes. Those are this study's inputs and its known numbers, listed below with paths.

Searched: `grep -rIl -i -e ablat -e steer` over `../interp_research-drafts/studies/already-clean`,
`../interp_research-neurons-explain/infra`, `../interp_research-neurons-harvest/infra`, and the main worktree's
`studies/` and `infra/` (read only); the bank directories of both neurons worktrees; the S3 prefix
`s3://pg-lineage-769063704696/results/neurons/` (listed 2026-10-25, profile fuelos, us-east-1); the neurons-explore
worktree. Superseded and closed documents were read, not skipped.

## 1. Interventions on these neurons or models: none

| item | where | status |
|---|---|---|
| X2 "steer and guess" (add `α · W_down[:, i]`, sample, blind re-explanation) | `../interp_research-drafts/studies/already-clean/SPEC_D1.md` §0c row X2; prediction in `JOURNAL.md` line 95 ("X2: steering-lens agreement above shuffled … probability 0.7") | **specified, never run.** No `x2` directory under `../interp_research-neurons-harvest/bank/neurons/x/` (only `center_probe`); no X2 prefix under `s3://…/results/neurons/` (prefixes: manual, transcripts, w0, w1, w2c, w2d, w3, w4, w5, w5_run1–6, x); the write-up says so: `writeup/stories/G_cross_model_deep.md` line 647, "No interventions." |
| neuron ablation code touching these models | `infra/aws_pg/jobs/*`, `infra/pg/*` in the main worktree (the neurons worktrees carry the same files) | none. The only file naming one of these models and the word "ablation" is `infra/pg/stagediff_models.py` line 12, where `--bos-ablation` means a BOS-token setting, not a neuron |
| the essay's ablations (double-negative echo, weak activations, attribution circuits) | essay.md lines 305, 373, 395, 445 | Goodfire's runs on their models; not ours; cited in `LIT.md` |
| `S3 results/neurons/off/` | — | does not exist yet; every NEURONOFF prefix is fresh |

## 2. Observational measurements this study reuses (inputs and known numbers)

| measurement | path | value used here |
|---|---|---|
| Q4B harvest, 50M corpus, all neurons top-50 + stats, 720 poles' top-1000 | `../interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/q4b/` (`manifest.json`, `controls.json`, `topk/`, `stats/`, `poles/top1000.npz`) | revision `906bfd4b4dc7f14ee4320094d8b41684abff8539`, 52,442,093 scored tokens, 3,922 tokens/s on L40S, transformers 5.9.0 |
| G4 harvest | `…/w1/g4/1/out/g4/` | revision `cc012e0a6d0787b4adcc0fa2c4da74402494554d`, BOS id 2, 53,512,674 scored tokens, 3,566 tokens/s |
| O7 harvest at T_15 | `…/w1/o7_t15/1/out/o7_t15/` | `allenai/Olmo-3-1025-7B` branch `stage1-step1413814`, sha `373bad25002f1624757a73235c5ca844c6375c25`, BOS id 100257, 50,515,866 scored tokens, 3,335 tokens/s, Hub download in-job, L40S |
| **known number for the first GPU run**: mean NLL over the first 120,000 corpus targets (harvest rule) | each harvest's `controls.json` → `nll_corpus_first_120k.mean_nll` | Q4B 3.0893311075846355; G4 3.002326672363281; O7 2.675372037760417 |
| G0 pass-through of the MLP hook (the hook reads the model's own down_proj input) | same `controls.json` → `G0` | max per-layer ratio Q4B 0.00496, G4 0.00420, O7 0.00511 (tolerance 0.01); both registered failing inputs fired (activation swap: 33 / 31 / 32 layers over tolerance; u × 1.1: 36 / 34 / 32) |
| G1 wikitext parity on C0 | `…/w1/q4b/1/out/c0/controls.json` | 2.244386524302183 against the banked STAGEDIFF 2.2444 (pass) |
| per-pole classes, explanations, blind-text scores (600 poles per model) | `../interp_research-neurons-explain/bank/w5/verdict/samples/q1_<Q4B|G4|O7>_poles.jsonl`; aggregate `bank/w5/verdict/metrics.json` sha256 `a95bfa57bfe65246b00950d094f9fee5e87743ec2945296d1337b59a1e717e16` | class counts ONE / UNK / TWO-REL / UNREL / RARE: Q4B 358 / 192 / 34 / 8 / 8; G4 338 / 219 / 36 / 7 / 0; O7 311 / 249 / 36 / 4 / 0 |
| corpus token arrays and document offsets per tokenizer | `../interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus/tok/<qwen3|gemma3|olmo3>/`; S3 copy `s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus` | held-out context selection, collateral sample |
| Arm B poles' blind-writer positive scores (score = max a over the text / corpus max|a|; θ_s = 0.3153) | the same `q1_*_poles.jsonl`, field `texts.pos` | G4 L07N10202- 0.69–0.92; G4 L06N599+ 0.42–0.76; G4 L08N7823+ 0.49–0.69; Q4B L11N5238+ 0.69–0.85; Q4B L27N2924- 0.56–1.04; Q4B L08N3398- 0.50–0.90; Q4B L04N5165+ 0.32–1.14 (all 5 of 5 strong) |
| per-checkpoint probe (O7 grid only) | `../interp_research-neurons-harvest/bank/neurons/x/center_probe/1/out` | not used; O7 at T_15 only |

## 3. Known defects in the inputs that touch this study

- **F41** (parent, found 2026-10-24): negative poles' explainer prompts showed the positive pole's
  promoted/suppressed vocabulary line. Classes moved within noise. Arm A uses only the class label; Arm B's
  three negative poles (G4 L07N10202-, Q4B L27N2924-, Q4B L08N3398-) have explanations about input tokens, not
  promoted words, so the labels stand (`../interp_research-drafts/studies/already-clean/handoff/S6.md`).
- **F42**: G4's first-token pile sits at window position 1 in layers 10–11 (25 CRLF-split windows). Window
  position 1 is inside our ablation mask domain. Any held-out context or collateral position at window
  position 1 in G4 L10–L11 is flagged in the per-context record (`pos` field) and the share is reported.
- **Explainer model split by depth** (parent RESULTS footnote): per-pole classes depend on the explainer model
  for about 28% of poles, Opus for shallow, Sonnet for deep poles. ONE versus UNK is therefore partly an
  explainer-model contrast in the deep tercile. NEURONOFF reports Arm A split by explainer model as a frozen
  secondary row (SPEC §7.4).
- The parent's judge-control caveat (p_u 0.206 sensitivity) concerns Q2 and does not touch Q1 classes.

## 4. Earlier programs: lessons that bind this design

- Archived lineage program, `studies/lineage/STATE_2026-09-04.md` lines 18 and 78–85: a set ablation that looked
  expensive against a count-matched control was cheaper than an energy-matched control (+49.14 against +260.1);
  rule recorded there: "Any future ablation must report BOTH a count-matched and an energy-matched null." This
  study matches controls on count (sign rate) and on energy (mean |a| and held-out median |a|) and reports the
  realized removed norm `|a| · ||W_down[:, i]||` on both sides (SPEC §4.2, §6.4).
- `studies/lineage/2026-09-04_DIRECTION_CLOSEOUT.md` lines 283–291: ablation conclusions are fragile to the
  ablation method (zero against mean). This study uses zero ablation only, states it, and does not generalize to
  mean ablation (SPEC §8 threat T7).
- STAGEDIFF and SINKPATCH (main worktree, closed): residual-stream patching at token positions in MolmoAct2 and
  Qwen3-4B-Instruct-2507; no neuron-level intervention; no overlap with these poles.
- Untracked studies in the main worktree (`studies/depthanchor`, `depthopen`, `nomix`, `postcheck`): none
  intervenes on Q4B, G4 or O7 neurons (grep 2026-10-25; depthanchor's "ablation" concerns VQ codes in a
  robot policy).
