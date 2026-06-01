# Per-Head Routing Experiment — Launched

**Time:** 2026-04-18 16:09 UTC
**Branch:** exp/extract-headroute
**Compute:** GH200 (ubuntu@192.222.50.71)

## Status

Pre-registration committed. 6 experiments launched sequentially on GH200:
1. HR_copy_s42 — copy task
2. HR_assoc_recall_s42 — associative recall
3. HR_addition_s42 — binary addition
4. HR_ca_r90_s42 — cellular automaton Rule 90
5. HR_dyck2_s42 — Dyck-2 bracket completion
6. HR_gol_hilbert_s42 — Game of Life Hilbert encoding

Each: 50k steps, seed=42, batch=32, lr=3e-4.

Smoke test (dry-run) passed: 113,096 trainable params, gate logging works.
Venv created at ~/gemma4 on GH200 (torch 2.5.1, transformers 5.5.4).

## Architecture

PerHeadRouter: hooks into GemmaSlice L24-29 attention o_proj inputs,
captures per-head pre-o_proj activations (192 heads total), applies
learnable softmax gate, routes through frozen o_proj.

## Estimated timeline

~40 min per condition (A7 copy was 37 min on H100; GH200 similar).
6 conditions sequential = ~4 hours. Expected completion ~20:00 UTC.
