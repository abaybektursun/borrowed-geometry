# Experiment log — Walker2d compression Phase 1 (E0 layer-drop)

**Branch**: `exp/walker2d-compress`
**Server**: L40S `ubuntu@54.210.7.55` (Agent 4)
**Plan**: `research/2026-04-27_walker2d_compress_plan.md`

Append-only. Each event timestamped UTC.

---

## Round 1 — sequential E0 variants

| order | run | tmux | log | config | status |
|---|---|---|---|---|---|
| 1 | E0_3L_named_s42 | `e0_3l` | `logs/walker2d-compress/E0_3L_named.log` | `configs/E0_3L_named_walker2d_medium_s42.yaml` | pending |
| 2 | E0_5L_s42 | `e0_5l` | `logs/walker2d-compress/E0_5L.log` | `configs/E0_5L_walker2d_medium_s42.yaml` | pending |
| 3 | E0_2L_named_s42 | `e0_2l` | `logs/walker2d-compress/E0_2L_named.log` | `configs/E0_2L_named_walker2d_medium_s42.yaml` | pending |
| 4 | E0_1L_27_s42 | `e0_1l27` | `logs/walker2d-compress/E0_1L_27.log` | `configs/E0_1L_27_walker2d_medium_s42.yaml` | pending |
| 5 | E0_1L_26_s42 | `e0_1l26` | `logs/walker2d-compress/E0_1L_26.log` | `configs/E0_1L_26_walker2d_medium_s42.yaml` | pending |
| 6 | E0_1L_24_s42 | `e0_1l24` | `logs/walker2d-compress/E0_1L_24.log` | `configs/E0_1L_24_walker2d_medium_s42.yaml` | pending |

Queue: `scripts/walker2d_compress_queue.sh` runs sequential, watches each tmux for exit
before launching next.

---

## Live progress

(append entries below as evals come in)

