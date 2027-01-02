# Exp 20F — SOTA Head-to-Head & Confound-Closure Kill-Tests (Stages A–E)
- Models: `[]` | Stages: `['E']` | Dry: `False`
- Disjoint Haystack: `True` (`wt2_texts[240:]`, zero overlap with `wt2_texts[:240]`)
- SLEB Config: `n_chunks=128`, `seq_len=2048`, `batch_size=4` (`WT2-train`)
- Healing Config: `heal_mix=wt2`, `steps=200`

## Stage E — `LongPPL` Head-to-Head (`n_valid=163/163`, `long_len=2048`, `short_len=64`)
