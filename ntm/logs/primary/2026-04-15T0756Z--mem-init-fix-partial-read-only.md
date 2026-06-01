# 2026-04-15T07:56Z — mem_init_fix is a PARTIAL fix: read-only lookup table

## TL;DR

Mid-training dump of `A5_mem_init_fix/42` (step ~4000) shows:

```
read  addressing entropy mean: 0.018   (near one-hot)
write addressing entropy mean: 4.852   (= log(128), fully uniform)
shift_read:  [0.935, 0.007, 0.059]     gamma_read:  5.29
shift_write: [0.754, 0.235, 0.011]     gamma_write: 1.09
```

Read addressing is now **content-sharpened** (peaky on specific rows).
Write addressing is **still uniform**. The randn mem_bias breaks symmetry
on the read side but not the write side.

## Why reads broke symmetry but writes didn't

With `mem_bias = randn(N,M) * 0.05`, the 128 memory rows start as
distinct random vectors. A read key `k` has a non-degenerate cosine
similarity profile across rows → content addressing produces a peaky
`w_read_c` → after sharpening, reads hit specific rows.

For the write head, the key projection would likewise produce peaky
`w_write_c`. But writes additionally interpolate with `w_prev`, and
`w_write_prev` is initialised uniform in `init_state`. If the
interpolation gate `g_write ≈ 0` (observed `gamma_write ≈ 1.09` is
consistent with small `g_write`; there is no pressure to sharpen
something that is already uniform), the uniform `w_prev` wins and
`w_write` stays uniform step-to-step. Uniform writes broadcast the
SAME update to every row, so the random row differences from init
are **preserved** (not amplified, not collapsed — identical update
applied to all rows).

## What the memory has become

Effectively a **static, random-init, learnable-as-a-whole lookup
table**. Read head uses content addressing to select specific rows.
Writes are a uniform broadcast that shift all rows by the same
vector on every step — equivalent to a learned global offset, not
slot-specific storage.

This is strictly richer than the crippled baseline (where reads were
also uniform, so reads returned the row average = a constant). Reads
now differentiate, so the NTM read output varies with the query.

But it is still **not sequence-dependent memory** — the writes don't
store new information at specific slots. The memory functions like
a fixed learned codebook, not like a RAM.

## Early L20/L30 signal

| run | step | L20 | L30 | L60 |
|---|---|---|---|---|
| A5_mem_init_fix/42 | 2000 | 0.208 | 0.326 | 0.429 |
| A5_mem_init_fix/42 | 4000 | 0.091 | 0.257 | 0.416 |
| A5_mem_init_fix/42 | 6000 | 0.051 | 0.240 | 0.397 |
| A5_mem_init_fix/1337 | 2000 | 0.244 | 0.322 | 0.444 |
| A5_mem_init_fix/1337 | 4000 | 0.100 | 0.230 | 0.421 |

Crippled-memory A5 at equivalent early steps typically had L20 ~0.20
at step 2k (matches) but reached L20 ~0.15 at step 6k. mem_init_fix
is at **L20=0.051 at step 6k** — faster convergence on in-distribution
copy. L30 still 0.24 at 6k; remains to be seen if the final L30 (at
50k) is lower than the crippled baseline distribution (0.14–0.30).

**Predictions updated**:
- L30 final for s42: 0.08–0.15 (a bit better than best-basin baseline)
- L30 final for s1337: 0.08–0.15 (seed variance collapses if reads
  dominate, because read side is no longer the bottleneck)
- If instead L30 ends in the 0.20–0.30 range, the read-side fix alone
  is insufficient — writes matter.

## Should I launch a second-patch experiment?

Candidate second patch: also break write-side symmetry in `init_state`:

```python
# Instead of uniform w_write init:
w_write = torch.full((B, N), 1.0 / N, ...)
# Try biased init (softmax of randn, per-batch):
w_write = F.softmax(torch.randn(B, N) * 2.0, dim=-1)
```

Or make `mem_bias`-aware content-addressing force non-uniform
`w_prev` via a training-time warmup on the write head.

**Decision**: do NOT launch the second patch yet. Reasons:
1. GPU is fully occupied. mem_init_fix s42/s1337 + sweep s101/s202.
2. The first-patch result is informative even if writes stay uniform
   — it tests whether a static learned codebook with content-addressed
   reads is enough to improve length-gen.
3. If s42/s1337 L30 ends < 0.15, the read-only fix is sufficient and
   the paper gains a clean "read-addressing suffices, writes don't"
   finding.
4. If s42/s1337 L30 ends ≥ 0.20, the write-side patch is the next
   experiment and should be queued with full knowledge of whether
   the read-side fix moved the needle at all.

## H100 state (07:56Z)

| run | step | L20 | L30 | notes |
|---|---|---|---|---|
| A5_smooth_sharp/101 | 24000 | 0.0002 | 0.278 | sweep, crippled mem |
| A5_smooth_sharp/202 | 22000 | 0.011 | 0.203 | sweep, crippled mem |
| A5_mem_init_fix/42 | 6000 | 0.051 | 0.240 | partial fix, reads work |
| A5_mem_init_fix/1337 | 4000 | 0.100 | 0.230 | partial fix |

Sweep runs both at ~24k/22k of 50k. mem_init_fix runs at ~6k/4k of
50k. Sweep finishes ~2h from now, mem_init_fix ~4h from now.

## Coordination

- Not committing the partial-fix finding to main. Stays on
  `exp/A5_mem_init_fix` worktree log folder.
- Not touching write head yet.
- Not touching agent-3 branches.
