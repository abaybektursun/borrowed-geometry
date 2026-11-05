# DEPTHANCHOR — is MolmoAct2-Think's depth map load-bearing or decoration?

**Status: CLOSED — the label is H_epi.** The answer is in [`CLOSEOUT.md`](CLOSEOUT.md), every number with
its artifact is in [`results/RESULTS.md`](results/RESULTS.md), and what each instrument is against is in
[`results/INSTRUMENTS.md`](results/INSTRUMENTS.md).

MolmoAct2-Think-LIBERO's action expert does not read its own depth grid as a map, and barely reads it at
all: shuffling all 100 depth cells moves the action by **0.00087** of what swapping the image does, against
a frozen margin of **0.11**. Removing the depth prefix entirely moves it 1.66× the flow sampler's own
seed-to-seed noise. Forcing the gate 55× wider changes that by 1.33×, not 55×. All four LIBERO suites
confirm it: C-shuffle 39/40 against C-normal 40/40, with C-fresh — which edits nothing — also 39/40.

Read [`SPEC.md`](SPEC.md) for the pre-registration: §1–§12 as written before any compute, §13 the
amendments A0–A20 each with the code fact or measurement that forced it, §14 the exploratory addendum.
[`JOURNAL.md`](JOURNAL.md) is the dated record and holds the predictions, written before each unblinding,
the freeze, the unblinding and the critic pass. [`CLAIMS.md`](CLAIMS.md) is one line per load-bearing
claim with its status and artifact.

The question: before every action, the checkpoint generates a 10×10 grid of 128 learned depth codes and
the action expert conditions on it. The paper calls it "an interpretable intermediate prediction" and
reports no ablation, corruption or steering of it. Does the action expert read it as a map (H_geo), as an
undifferentiated signal (H_gate), or not at all (H_epi)?

## Layout

| path | what |
|---|---|
| `SPEC.md` | the pre-registration and its amendments |
| `JOURNAL.md` | date · what changed · why · what is open; predictions before unblinding |
| `CLAIMS.md` | the claims record |
| `results/<cell>/<n>/out/` | `metrics.json` and every banked artifact, one directory per launch |
| `results/figures/` | F1–F9, regenerated after the adversarial audit |
| `results/INSTRUMENTS.md` | what each instrument is against, and the four measured conventions — outcome-independent |
| `handoff/` | one file per session: cells run, unrun, parked, and the next command |
| `CLOSEOUT.md` | the answer, what it does not say, and what would change it |

## Code

| module | role |
|---|---|
| `infra/pg/depthanchor_core.py` | pure numpy: units, the nine edits, the projection, the statistics, the gates, the §6 decision rules. `python -m infra.pg.depthanchor_core` is its self-test |
| `infra/pg/depthanchor_frames.py` | the 120-frame pack, drawn from one master seed |
| `infra/pg/depthanchor_model.py` | the actor over `predict_action`, the released VQ-VAE and Depth-Anything, the depth-gate readouts |
| `infra/pg/depthanchor_libero.py` | the LIBERO environment, the camera bank, the closed-loop arms |
| `infra/pg/depthanchor_cells.py` | the cells and the aggregation into the decision |
| `infra/pg/depthanchor_figures.py` | F1–F9 |
| `infra/aws_pg/jobs/depthanchor_figures.py` | redraws every figure and the gallery from banked artifacts only |
| `infra/aws_pg/jobs/depthanchor_dryrun.py` | the offline gate: the whole pipeline minus the model forward, with planted physics the rules must recover |
| `infra/aws_pg/jobs/depthanchor_preflight.py` | ten stages: env, camera bank, G3, the frame pack, the model, latency, G0, G1/G2, G1B, and the closed-loop known number |
| `infra/aws_pg/jobs/depthanchor_gates.py` | O-seed, O-ceiling, O-shuffle, the gate cells, the room checks, the frozen margin |
| `infra/aws_pg/jobs/depthanchor_contrast.py` | O-target-k, O-bg-k, O-random-k, O-const, O-cell, and the unblinding |
| `infra/aws_pg/jobs/depthanchor_loop.py` | the seven closed-loop arms |
| `infra/pg/vendor/molmoact2/` | Ai2's own depth-annotation and reconstruction scripts, byte-identical, with sha256 |
| `infra/pg/depthanchor_rowindex.json` | where every row of the LIBERO dataset actually lives, scanned from the data files because the released `meta/episodes.data/file_index` does not match the shipped sharding (claim D-14) |
| `scripts/depthanchor_watch.py` | compact status for a job prefix, from `metrics.json` only — never `job.log` |
| `scripts/depthanchor_launch.sh` | launches a session with the parameters the preflight MEASURED, and refuses if its verdict is not ready |
| `scripts/depthanchor_pull.sh` | pulls a job's artifacts into `results/`, leaving the big arrays in S3 |
| `scripts/depthanchor_report.py` | assembles `results/RESULTS.md` and `verdict.json` from banked artifacts only |
| `studies/depthanchor/checks/` | the interval calibration behind A10, and the critic brief |
