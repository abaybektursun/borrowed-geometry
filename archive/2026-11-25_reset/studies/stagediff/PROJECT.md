# STAGEDIFF — project management

Live file. One line per change of state. The spec (`SPEC.md`) is frozen at the freeze tag;
this file is not.

## 1. Hour ledger (20 h task + 2 h summary; Toggl, screenshot into the doc)

Counted: coding for the project, reading chosen for it, analysis, planning, the write-up. Not counted:
generic setup, GPU wait, general learning done before problem choice, the form answers. The pre-existing
weights cache, launcher, loaders and forward shells are infrastructure and are named as such in the
write-up.

| session | wave | planned h | actual h | notes |
|---|---|---|---|---|
| S1 | W0 substrate: seed, modules, dry-runs, smoke, preflight | 4.0 | | |
| S2 | W1 battery + phenomenon gate + threshold freeze | 3.0 | | |
| S3 | W2 fits + profiles | 3.5 | | |
| S4 | W3 pairs + W4 unblind | 4.0 | | |
| S5 | closeout: registry, figures, critic, doc | 3.5 | | |
| S6 | executive summary + form answers | 2.0 (separate) | | user's voice only |
| **total** | | **18.0 + 2.0** | | |

## 2. Cell roster (fresh S3 prefix per attempt; STATUS is the only liveness source)

| cell | job | args | lane | budget-min | prefix | state |
|---|---|---|---|---|---|---|
| seed | `SEED_REPOS=C3,C5,C6,P0 SEED_TAG=stagediff seed_launch_cpu.sh` | — | AWS CPU | 360 | `seed/stagediff/` | run 2026-09-05T01:34Z DONE |
| smoke-C0 | `stagediff_battery` | `--ckpt C0 --smoke` | AWS | 35 | `results/stagediff/w0/smoke-C0/2` | run 2026-09-05 exit 0 |
| smoke-C4 | `pipeline` (battery --smoke, fit --smoke) | `--ckpt C4` | AWS | 50 | `results/stagediff/w0/smoke-C4/3` | run 2026-09-05 exit 0 (both steps) |
| smoke-C1 | `pipeline` (battery --smoke, fit --smoke; 4.57.1 venv) | `--ckpt C1` | AWS | 55 | `results/stagediff/w0/smoke-C1/2` (battery), `/3` (fit) | run 2026-09-05 exit 0 |
| preflight | `stagediff_preflight` | `--n-seqs 64 --seq-len 128 --dim-batch 32` | AWS | 150 | `results/stagediff/w0/preflight/3` (/1 and /2 died at load, §15.9, §15.11) | run 2026-09-05 PASS |
| bat-C0..C6 | `stagediff_battery` | `--ckpt Cn --bos-ablation` | AWS | 45/55 | `results/stagediff/w1/bat-Cn/2` (/1 superseded, §15.15) | run ×7, exit 0 |
| fit-C0a, fit-C0b | `stagediff_fit` | `--ckpt C0 --corpus-half a|b --dim-batch 32` (C0 lens = merge) | AWS | 100 | `results/stagediff/w2/fit-C0a/1` … | run ×2, exit 0 |
| fit-C1..C6 | `stagediff_fit` | `--ckpt Cn --dim-batch 32` | AWS | 150/160 | `results/stagediff/w2/fit-Cn/1` | run ×6, exit 0 (J-lens band VOID on C3..C6) |
| pair-H5, pair-H5p, pair-H1, pair-H4 | `stagediff_pair` | `--hop … --parent-fit … --child-fit …` | AWS | 120 | `w3/pair-H5/2`, `pair-H5p/1`, `pair-H1/3`, `pair-H4/2` (earlier attempts superseded, §15.18–19) | run ×4, exit 0 |
| verdict | `scripts/stagediff_verdict.py` | banked JSON | laptop | — | `studies/stagediff/results/verdict/` | run 2026-09-05T05:34Z (unblind) |

Status-report headline format: `run/unrun/parked = a/b/c of 24`. **Final: 24/0/0** (plus superseded attempts w0/*/1–2, w1/*/1, w3/pair-H1/1–2, pair-H4/1, pair-H5/1).

## 2b. Post-unblind cells (review 2026-09-05; exploratory, SPEC §15.20)

| cell | job | args | budget-min | prefix | state |
|---|---|---|---|---|---|
| probe-C0 | `stagediff_probe` | `--ckpt C0 --bos --lens-sizes --released --fit fit-C0a,fit-C0b` | 60 | `results/stagediff/w5/probe-C0/1` | 2026-09-05 13:36–13:49Z exit 0 |
| probe-C4 | `stagediff_probe` | `--ckpt C4 --bos --lens-sizes --fit fit-C4` | 60 | `results/stagediff/w5/probe-C4/1` | exit 0 |
| probe-C5 | `stagediff_probe` | `--ckpt C5 --bos --lens-sizes --hop H5 …` | 75 | `results/stagediff/w5/probe-C5/1` | exit 0 |
| probe-C6 | `stagediff_probe` | `--ckpt C6 --bos --lens-sizes --hop H5p …` | 75 | `results/stagediff/w5/probe-C6/1` | exit 0 |
| i2m-H5, i2m-H5p | `stagediff_probe --i2-matched --trace-fullvocab` | E3 | 100 | `results/stagediff/w6/i2m-H5/1`, `…/i2m-H5p/2` (attempt 1 stalled, killed) | 14:47–15:03Z exit 0; 15:36–15:56Z exit 0 |
| i2mb-H5, i2mb-H5p | `stagediff_probe --i2-matched --em-target perp [--n-pcs 8]` | E3b (added 16:00Z) | 60 | `w6/i2mb-H5/1` (3-PC), `/2` (8-PC); `w6/i2mb-H5p/3` (8-PC; attempts 1 and 2 stalled/silent, killed) | 16:07–16:40Z, 16:19–16:56Z, 16:43–16:59Z, all exit 0; the energy match failed by design on most layers (the job stamps VOID and keeps its arms) |
| i2mc-H5p, i2mc-H5 | `stagediff_probe --i2-matched --em-target perp --em-base pc1,orth --em-match layer,band --n-em 3` | E3c (review-3, 2026-09-06) | 60 | `w6/i2mc-H5p/1`, `w6/i2mc-H5/1` | 01:19–01:46Z, both exit 0 on g6e.2xlarge, no stall; H5: all four families matched; H5′: PC1 band-matched, orthogonal unmatched |
| i2md-H5p, i2md-H5 | `stagediff_probe --i2-matched --em-target perp --em-base mu,orth --em-match layer --n-em 3` | E3d (review-4, 2026-09-06) | 60 | `w6/i2md-H5p/1`, `w6/i2md-H5/1` | launched 17:54Z on g6e.2xlarge |
| rot-floor-C0 | `stagediff_rotfloor` | E2: fit-C0a vs fit-C0b | 35 | `results/stagediff/w6/rot-floor-C0/1` | 15:11–15:22Z exit 0 |
| rank-C0..C6 | `stagediff_rank` | E1: three start tokens | 35 (45 for C1, C2) | `results/stagediff/w6/rank-<C>/1` | 15:23–16:01Z, all exit 0 (C2 on g5.4xlarge, the rest g6e.2xlarge) |

## 2c. Compute reconciliation (review defect F10; from artifacts, 2026-09-05 14:50Z)

- S3 holds 39 attempts over 27 cells before w6: w0 11 (preflight ×3, smoke-C0 ×2, smoke-C1 ×3, smoke-C4 ×3), w1 8, w2 8, w3 8, w5 4.
  Superseded attempts = 39 − 27 = 12 (the earlier note said 8).
- In-job spans (`started_utc` → `updated_utc` of each attempt's `metrics.json`): w0 0.68 h (5 of 11 attempts wrote metrics),
  w1 0.56 h, w2 4.54 h, w3 2.27 h, w5 0.49 h → 8.5 h inside jobs. Boot + weight sync + teardown is not inside the span; at
  4–6 min per attempt over 39 attempts that is 2.6–3.9 h more, so the study's GPU time before w6 is 11–12.5 GPU-hours on
  g6e.2xlarge (the earlier "about 20 GPU-hours" counted budgets, not use). w6 adds about 3 GPU-hours of budget.
- Cost Explorer (`aws ce get-cost-and-usage`, profile fuelos, 14:50Z): only "EC2 - Other" rows so far ($3.31 on 09-03, $4.57 on 09-04,
  $0.69 on 09-05: EBS and transfer), no compute rows yet; the reconciliation against dollars is redone when it populates.
- w6 (17:00Z, before E3c): 16 attempts over 12 cells in S3 (i2m ×3 attempts, rot-floor ×1, rank ×7, i2mb ×5 attempts); 13 produced
  metrics with 2.0 h in-job (the two killed stalls and the silent g5.xlarge launch produced none; the three lost about 1.2 h of
  instance time); with boot + sync the review's cells add about 3.5–4.5 GPU-hours, so the study total is roughly 15–17
  GPU-hours on g6e/g5-class instances.
- E3c (2026-09-06 01:19–01:46Z): two more attempts, both clean, about 0.5 h in-job; study total roughly 16–18 GPU-hours.
- Hour ledger (§1): the user's; not filled by the executor.

## 3. Gates (Definition of done, from the research-spec skill)

- [ ] Literature searched under the field's terms; queries recorded (§13 of spec).
- [ ] Decision named; hypotheses predict opposite outcomes; decisive experiment is one pair job; pre-mortem responses in §14.
- [ ] Measurement written with intervals (§2); refutation table (§1); thresholds ⟨set at freeze⟩ filled from W0/W1 control data; empty results template and grid exist (§11).
- [ ] Each claim has positive control, null, shuffle (§5); split, k = 10, BH q = 0.10 specified (§7).
- [ ] No baseline from prose; code verified against the tree at freeze; NEW/REUSED ledger verified line by line; dry-runs pass with samples.
- [ ] Own worktree; pinned env logged (`manifest.json`); seeds logged; infrastructure checklist below; smoke reproduced on a tiny slice; ephemeral compute only.
- [ ] Runbook: preflight first, sample check second; predictions logged before unblinding; every fork resolved; sessions partitioned with handoff files.
- [ ] Sample path fixed; registry and figure list specified; citation checks recorded in `CLAIMS.md`.
- [ ] Closeout rules: no imported thresholds; no rule swap after unblinding; regenerate after critic.

## 4. Infrastructure checklist (filled before the first `pg run`)

| item | value | verified |
|---|---|---|
| launcher | `./infra/aws_pg/pg run <module> --args " …" --budget-min N --weights <dirs> --s3-prefix results/stagediff/… --json` | `pg --help` ran; `pg ps` idle |
| instance | `g6e.2xlarge` (fallback `g6e.4xlarge`), quota 4 concurrent, on-demand | skill |
| AMI | `ami-0cee78ee4b1c24614`, torch 2.12, transformers 5.9.0, einops 0.8.2, huggingface_hub 1.16.1 | `bake_env.sh` |
| weights | `s3://pg-lineage-769063704696/weights/hf/hub/`: C0..C6 and P0 present (C3, C5, C6, P0 seeded 2026-09-05) | `matrix_repo_facts.json:_meta.bucket_dirs` (22 dirs, refreshed 2026-09-04) |
| datasets | S3 cache has `Salesforce/wikitext` (wikitext-2 only), `cais/mmlu`, `trivia_qa`; wikitext-103 downloads in-job | `aws s3 ls` |
| pins | C1, C2 → 4.57.1 venv via `stagediff_models.ensure_pin` (same builder); MolmoAct2 → 5.9.0 | `stagediff_models.ROSTER` |
| lens library | vendored `infra/pg/vendor/jlens` @ 581d3986 (sha256 in `VENDOR.md`); no pip at job time | spec §15.6 |
| known number | `neuronpedia/jacobian-lens` @ `0731326e`, `qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt` (459 MB) + `config.yaml` | HF API |
| results | `results/stagediff/<wave>/<cell>/<attempt>/{job.log,out/,STATUS}`; poll `out/metrics.json`, never `job.log` | skill |
| watch | `pg watch <prefix>`; `pg audit` after launch; `pg reconcile` for the fleet | skill |
| kill | `pg kill --job <prefix>` / `--all` | skill |
| dollars | secondary unit; GPU-hours primary (§12). | — |

Orphan reaper schedules for terminated instances exist (`pg audit`); harmless, an
operations item under `infra/aws_pg/operations/`, not this study's.

## 5. Open items and external dependencies

| item | owner | needed by |
|---|---|---|
| HF token in SSM `/pg-lineage/hf-token` valid for Hub downloads (Molmo repos ungated) | infra | W0 seed |
| Read 2607.14280 in full (bears on I3) | executor, counted hours | before W3 |
| `ROBOT_VOCAB` written and hashed (73 words, `stagediff_items.ROBOT_VOCAB_SHA256`) | done 2026-09-04 | before W2 |
| Critic (a different model) reads W1 samples and W4 artifacts | user spawns | S2, S4 |

## 6. Deliverable mapping (form questions → artifacts; answers written by the user)

| form question | artifact |
|---|---|
| Q1 question | spec §1 |
| Q2 why interesting | spec §1 decision; Nanda lanes: model diffing, J-Lens limits, post-training stages |
| Q3 conclusions | prediction grid §11 filled; numbered Results in the closeout |
| Q4 technical setup | spec §2 (models, items, prompts, metrics), §4 data |
| Q5 strongest evidence against | refutation table §1 with the observed values; nulls and VOIDs |
| Q6 limitations | threats §8 with what was and was not mitigated |
| Q7 LLM use and checks | `checks/` reports, journal sample-check entries, recomputed headline numbers |
| Q8 prior experience | user |
| doc executive summary | F1–F6, ≤ 600 words, randomly drawn samples right after it |
