# 2026-04-16 14:00Z — GoL 2D experiments launched

## What
Implemented GameOfLifeTask (2D GoL next-state prediction via raster-scan flattening) and ran A0 vs A5 comparison with param-matched controls.

## Experiments run
- GoL_A0 s42, s1337 (LSTM 554K) — both complete
- GoL_A5 s42 (Gemma 6.07M) — complete. s1337/s99 NaN'd.
- GoL_A0big s42 (LSTM 6.07M, param-matched) — complete
- GoL_A1 s42 (identity 6.07M) — killed, not learning
- GoL_A5_hilbert s42 (Hilbert encoding) — complete
- GoL_A0big_hilbert s42 (Hilbert encoding) — complete

## Key finding
Param-matched LSTM beats frozen Gemma on GoL. 1000× 1D CA advantage collapses to neutral. Hilbert encoding helps all architectures equally. Encoding alignment is the structural boundary.
