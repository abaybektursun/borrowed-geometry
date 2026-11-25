# Inventory of the worktrees, 2026-10-31

There are 15 git worktrees, plus the new `-unite` that holds this file, and 4 closed branches with no worktree. No branch
holds all of the work. Numbers below were
read from the named artifact on 2026-10-31, not from prose. All paths are under `~/projects/`.

## 1. Results, by study

| study | where | status | result | artifact |
|---|---|---|---|---|
| STAGEDIFF | `interp_research`, main | closed | Robot fine-tunes lose strict next-token accuracy: LIBERO −0.096, DROID −0.123 (n 73) | `studies/stagediff/results/verdict/verdict.json → hops.{H5,H5p}.dB1` |
| SINKPATCH | `interp_research`, main | closed | Wikitext NLL recovery R. Logit bias: DROID 0.378, LIBERO −0.008. Parent residual across layers 12–31: DROID 0.431, LIBERO 0.629 | `studies/sinkpatch/results/verdict/verdict.json → hops.{H5p,H5}.B3.arms` |
| NOMIX | `interp_research`, untracked | notes, never run | Can old ability be kept with no old data? Four literature sweeps and a cell list | `studies/nomix/NOTES.md` |
| DEPTHANCHOR | branch `depthanchor`, no worktree | closed | Shuffling all 100 depth cells moves the action by 0.00087 of what an image swap does | `studies/depthanchor/results/contrast/1/out/aggregate.json` on that branch |
| DEPTHOFF | branch `depthoff`, no worktree | closed | Depth block not generated: 195 of 200 LIBERO episodes, against 194 of 200 with it. Wrong image: 0 of 10 | `studies/depthoff/results/verdict.json → pooled_rates` on that branch |
| DEPTHOPEN | branch `depthopen`, no worktree | closed | Depth reach of 0.018, 0.5 and 1 gives shuffle effects of 0.000963, 0.001122, 0.001037 | `studies/depthopen/CLOSEOUT.md` on that branch; not re-read at its JSON |
| POSTCHECK | branch `postcheck`, no worktree | closed | Re-measured the depth claims before a public message | `studies/postcheck/results/RESULTS.md` on that branch; not re-read |
| ALREADY-CLEAN D1 | `-drafts` (documents), `-neurons-explain` (verdict code and bank), `-neurons-harvest` (harvest code and bank) | closed | Mixed outcome. O7 late-born jobs judged unrelated: p_u 0.265 [0.211, 0.321], the H_SP label. Main job oldest: b 0.476 [0.436, 0.517] against a null 97.5th percentile of 0.449. One job: Q4B 0.597, G4 0.563, O7 0.518. Not understood: 0.320, 0.365, 0.415. Second-reader kappa: 0.180, 0.167, 0.070 | `-neurons-explain/bank/w5/verdict/metrics.json → q2.p_u, q2.birth_order, q1.<M>` |
| NEURONOFF | `-neuronoff`, `-neuronoff-code` | closed | Frozen rules cancelled both Arm A labels: the positive control failed on 41.7% (Q4B) and 37.1% (G4) of poles. Under the cancelled label: M −0.000101 and −0.0000348 nats. Arm B: 0 of 7 special | `studies/neuronoff/results/verdict_<M>_v2.json → pc_cancel_share, stats.own` |
| NEURONRW | `-neuronrw`, `-neuronrw-code` | closed | No frozen headline. Amended and exploratory: an input label agrees with the pole's top output tokens mostly when it names one of them. D_w literal 0.553, 0.618, 0.556; non-literal 0.086, 0.096, 0.030 | `studies/neuronrw/results/literal_split_<M>.json → arm0` |
| REALPROMPT | `-realprompt` | closed | Frozen: Q4B 3 not scorable, G4 3 refuted. Exploratory D1: 6 of 6 refuted. Pushing a code-construct neuron does not write that construct | `studies/x/realprompt/results/score.json`, `REPORT.md` |
| EVILQWEN | `-evilqwen` | closed | Recipe reproduces. Hostility B−A +2.46 [2.04, 2.88] on a 1–5 scale. Judge coherence 2.29, the frozen incoherent branch | `studies/x/evilqwen/bank/summary.json`, `REPORT.md` |
| NEURONSHOW, sessions 1–2 | `-neuronshow`, `-probe-session` | provisional | Small manual probes. O7 L30N6507− at dose 64 makes ` laboratory` once; one pulse then gives readable text and repeated pushing gives a loop. Q4B calibration failed and its cause is unresolved | `studies/neuronshow/RESEARCH.md`, `ARTIFACT_REVIEW2.md`, `probes/2026-10-27_s2/` |
| Field tracker | `-probe-session` | live | Outside projects, people and replication priorities | `studies/neuronshow/FIELD_TRACKER.md` |

The theory documents behind the neuron line are `-drafts/studies/already-clean/THEORIES.md`, `IDEAS.md` and
`DIRECTIONS.md`. Report G is `-drafts/studies/already-clean/writeup/stories/G_cross_model_deep.md`. I recounted its gate-closed
neurons (negative gate on all filled top-50 slots of both poles) from `-neurons-harvest/bank/neurons/w1/*/topk/layer_LL.npz`:
Q4B 14,710, G4 144, O7 41. These match.

## 2. Worktrees

| worktree `interp_research-…` | branch at head | holds | in `neurons/probe-session`? | uncommitted |
|---|---|---|---|---|
| (none, main) | `main` f818d849 | STAGEDIFF, SINKPATCH | yes | 4 untracked directories: `studies/{depthanchor,depthopen,nomix,postcheck}` |
| `-drafts` | `drafts/already-clean` 85ad5e37 | D1 documents, journal, stories | no, 107 commits | modified `walkthrough/index.html`; untracked `studies/neuron-followups/` |
| `-neurons-harvest` | `neurons/harvest` bca491a9 | harvest code; bank 37 GB, untracked | yes | none |
| `-neurons-explain` | `neurons/explain` 07339ac9 | explain and verdict code; bank 1.1 GB, untracked | no, 38 commits | none |
| `-neurons-explain-pin9a6562ac` | detached 9a6562ac | one pinned commit of the explain code | n/a | none |
| `-neurons-explore` | `neurons/explore` d832b80f | explain code at an earlier commit, plus an explorer site | no, 37 commits | untracked `infra/pg/neurons_explore.py`, `infra/pg/neurons_explore_site/` |
| `-neuronoff` | `neurons/off` b98c9eb4 | NEURONOFF documents; bank 35 MB | yes | none |
| `-neuronoff-code` | `neurons/off-code` 4a5de55a | NEURONOFF code | yes | none |
| `-neuronrw` | `neurons/rw` 25fd077e | NEURONRW documents; bank 280 MB | yes | none |
| `-neuronrw-code` | `neurons/rw-code` e40e190e | NEURONRW code | yes | none |
| `-evilqwen` | `neurons/evilqwen` 66a80aa0 | EVILQWEN | no, 8 commits | none |
| `-realprompt` | `neurons/realprompt` ea860dce | REALPROMPT | no, 2 commits | none |
| `-vast` | `infra/vast-neuronshow` b4406fc2 | Vast probe station | yes | none |
| `-neuronshow` | `neurons/show` 1c18283d | NEURONSHOW plan, probe server | yes | modified `mendeleev_spend.json`, 28 added lines; untracked `NOTEBOOK.md`, identical to the probe-session copy |
| `-probe-session` | `neurons/probe-session` 00bc709a | the most inclusive tip: harvest, off, rw, vast, show, session 2 | is the tip | none |
| `-unite` | `research/unite`, new, from 00bc709a | these documents | — | these documents, not committed |

Other items:

- `interp_research-mercator` is not a worktree. It holds one empty log file.
- Branches `depthanchor`, `postcheck`, `depthopen` and `depthoff` have no worktree. `main`'s untracked `studies/depth*` and
  `studies/postcheck` hold only the draft `SPEC.md`; the closed versions are on the branches.

## 3. Could the branches be merged into one?

Dry run with `git merge-tree` onto `neurons/probe-session`, which changed no worktree:

- `drafts/already-clean`, `neurons/evilqwen`, `neurons/realprompt` and `neurons/explain` merge in sequence with no conflict.
- `depthoff`, `depthopen` and `postcheck` each conflict only in `README.md`, the repo index.

I did not merge anything. I read "gather" as collecting the work to read it together.

## 4. Open items found while gathering

1. **Credentials.** `-probe-session/infra/vast/operations/probe_session_20261027/README.md:19` records that one raw Vast status
   call exposed rental AWS, Vast and Hugging Face credentials, and that they require rotation. I found no record that they
   were rotated. This is your action.
2. **Work that exists only as uncommitted files.** The explorer site in `-neurons-explore`, `studies/neuron-followups/` and the
   walkthrough edit in `-drafts`, and the spend rows in `-neuronshow`.
3. **Vast budget.** The session 2 handoff records $32.018 spent against the $36 program ceiling.
4. **The repo index on main is out of date.** `README.md` on main says "Live: Nothing" and lists none of the neuron studies.
