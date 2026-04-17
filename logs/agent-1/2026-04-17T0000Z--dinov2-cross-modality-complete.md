# 2026-04-17 00:00Z — DINOv2 cross-modality complete

## What
Ran frozen DINOv2-base L4-9 (vision-pretrained) on all 4 sequential tasks to test whether the borrowed-geometry effect is text-specific.

## Experiments run
- DINO_copy s42 — complete. L30=0.339 (Gemma: 0.137)
- DINO_assoc_recall s42 — complete. L4=0.303 (near-random; Gemma: ≈0)
- DINO_ca_r90 s42 — complete. L10=0.266 (Gemma: 0.0002)
- DINO_addition s42 — complete. L4=0.000, L8=0.023
- DINO_random_copy s42 — NaN'd at step 2464

## Key finding
Vision geometry fails on ALL tasks. H2 confirmed: text-pretraining specifically produces the sequential computation library. The paper title "Borrowed Geometry from Language Models" is justified — "language" is load-bearing.

## Catalog
68 runs indexed in results/catalog.jsonl.
