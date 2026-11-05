# Handoff — session 1: instruments, offline gate, environment

**State: the instruments are built and validated offline; the environment runs; G3 passes; no science
number has been measured yet.** The full preflight (`results/depthanchor/preflight/7`) is the first run
that touches the checkpoint.

## Cells run

| cell | prefix | result |
|---|---|---|
| seed (weights + dataset + code) | `s3://…/depthanchor/seed/` | DONE 21:11Z; manifest banked |
| offline gate (no GPU) | local, `python -m infra.aws_pg.jobs.depthanchor_dryrun` | GREEN: planted H_epi / H_gate / H_geo all recovered, with and without a 15 % edit-rejection rate |
| interval calibration (no GPU) | `studies/depthanchor/checks/interval_calibration.py` | banked in SPEC §13 A10 |
| preflight env + cam + orient | `results/depthanchor/preflight/6` | **G3 pass**: opencv 0.45 px vs robosuite's own projection, opengl 5.6 px, wrong camera 1232 px; rendered-depth 0.114 m (bound 0.15); exactly one convention passes |

## Cells unrun

`pack`, `model`, `latency`, `g0`, `refs` (G1/G2), `polarity` (G1B), `loop` (the 5-episode known number)
— all in flight as `results/depthanchor/preflight/7`. Then the gate session, the freeze tag, the
contrast session, the four closed-loop suites, the figures, the report and the critic.

## Cells parked

Nothing. `allenai/MolmoAct2-Think` (the un-fine-tuned Think checkpoint) is out of the first pass by
SPEC §4 and is not seeded.

## Environment facts earned (five failed attempts; see JOURNAL 22:05Z)

- `hf-libero` ships **no scene assets**; they come from `lerobot/libero-assets` (a dataset repo whose
  root IS the assets tree, 1.4 GB, 586 files) and are mirrored at
  `s3://pg-lineage-769063704696/depthanchor/libero_assets/v1/` — later sessions restore from there.
- `HF_HUB_OFFLINE` is read into a module constant when `huggingface_hub` is imported, so the fetch runs
  in a child process.
- The DLAMI holds the dpkg lock for the first minutes of boot: `apt-get -o DPkg::Lock::Timeout=900`.
- **No numpy pin is needed**: numpy 2.4.6 + robosuite 1.4.0 + mujoco 3.8.1 + torch 2.12.0+cu130 works.
- The projection convention is OpenCV-signed (`opengl=false`) and indexes the **raw** rendered depth
  buffer; robosuite's `get_camera_extrinsic_matrix` already applies its own 180° axis correction.

## Next command

```bash
# already running:
./infra/aws_pg/pg run infra.aws_pg.jobs.depthanchor_preflight --type g6e.2xlarge,g6e.4xlarge \
   --weights models--allenai--MolmoAct2-Think-LIBERO,models--allenai--MolmoAct-7B-D-0812 \
   --s3-prefix results/depthanchor/preflight/7 --budget-min 180

# when its verdict says ready_for_gates, with --cuda-graph from the latency stage's chosen_cuda_graph:
./infra/aws_pg/pg run infra.aws_pg.jobs.depthanchor_gates --type g6e.2xlarge,g6e.4xlarge \
   --weights models--allenai--MolmoAct2-Think-LIBERO \
   --s3-prefix results/depthanchor/gates/1 --budget-min 300 --args " --cuda-graph on"
```
