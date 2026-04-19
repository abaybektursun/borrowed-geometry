# LIMe Experiment — Launched

**Time:** 2026-04-19 02:49 UTC
**Branch:** exp/extract-lime
**Compute:** H100 (ubuntu@192.222.53.218)

## Status

7 experiments launched sequentially on H100:
1. LIMe_copy_s42 — sanity control
2. LIMe_assoc_recall_s42 — sanity control
3. LIMe_addition_s42 — sanity control
4. LIMe_ca_r90_s42 — sanity control
5. LIMe_dyck2_s42 — PRIMARY
6. LIMe_dyck2_s1337 — PRIMARY (second seed)
7. LIMe_gol_hilbert_s42 — secondary boundary test

Each: 50k steps, seed varies, batch=32, lr=3e-4.
Trainable params: 2,922,808 (q_proj + out_proj from 5376-dim dominate).

## Estimated timeline

~90 min per condition (with H100 shared GPU).
7 conditions sequential = ~10.5 hours.
Expected completion: ~13:20 UTC.
