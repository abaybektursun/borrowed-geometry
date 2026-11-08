# Files fetched by the head for the walkthrough's pictures

Each file here was copied once from S3 by the head (Fable), hashed, and committed. Data scripts read these files, never
S3. The laptop rule allows this because each fetch is small and the file is banked data, not weights.

| file | S3 object | bytes | sha256 | fetched (CST) | recorded in |
|---|---|---|---|---|---|
| `n2v_losses_t05.npz` | `s3://pg-lineage-769063704696/results/next_n2v/score-02/out/score/n2v/losses/t05.npz` | 464,987 | `7a913c9b4705e55f1d50e39c471c639b3a69d4caf562acc94205907485c56ed3` | 2026-11-08 16:40 | `studies/next/n2v/READ_n2v.md` §3 (same sha256) |

`n2v_losses_t05.npz` holds the 32-bit per-token losses for one held-out birth, side `L03N9245+` born at snapshot 6 (step 12,000), read at snapshot 5, the one before the birth,
over its five unit windows (8205, 8209, 8211, 8215, 8482). Keys are `<side>:c4|<window>|<kind>|<index>` with kind in
`clean`, `zero`, `fd`, `jvp`, `probe`; each value is 2,048 float32 losses. The meaning of the index (0 to 3) is defined
in `infra/pg/n2v.py` and `studies/next/07_PICKS/N2V_SPEC.md` §2; the data script states it in `data.js`. This file
serves picture M8 (one window token by token).
