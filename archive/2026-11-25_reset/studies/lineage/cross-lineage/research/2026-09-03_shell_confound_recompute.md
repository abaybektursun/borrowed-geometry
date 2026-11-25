# The shell confound, recomputed: what survives when the healthy arm is read off `before-text`

2026-09-03. Branch `science/mendeleev` @ `38c4a0a0`. Read-only analysis of banked artifacts plus one
new GPU instrument check. Every threshold and every ratio in this file comes from
`infra/pg/matrix_core.py` (via `scripts/matrix_verdicts.lost_record` / `align` and
`matrix_core.split_verdict`, `margin_lost`, `bootstrap_fraction`, `k_shell_parity`, `k_shuffle_null`,
`k_positive_control`, `tokenizer_gate`, `MIN_HEALTHY_MARGIN`). Nothing here is a hand-computed bar.
`matrix_core.py` was READ, never edited — another agent is repairing it in a different worktree.

## 0. What is actually banked (the census came first)

The brief says "every banked install row". `matrix_models.ROWS` marks four rows `install`:
**1a, 2, 2-10B, 3b**. Syncing every `metrics.json` under `s3://pg-lineage-769063704696/results/mdl/`
(41 records) and reading the arms off each shows how little of that is scoreable:

| row | record | n/half | arms banked | usable for this recompute |
| --- | --- | --- | --- | --- |
| 1a | `S3/1a_beh_1a_graft/w1t4` | 285 | before-text, before, after | **yes** |
| 2-10B | `S3/2-10B_beh/rs1` | 285 | before-text, before, after | **yes** |
| 2 | `mdl_metrics/2_beh_smoke` (local) | 57 | before-text, before, after | **yes, but SMOKE** |
| 2 | `S1/2_beh/af90`, `S1/2_beh/mi1` | 285 | before-text, before **only** | no `after` — not scoreable |
| 1a | `.../cache1`, `.../mi1` | 285 | before-text, before only | no `after` |
| 3b | `S4/3b_beh/rs1` | — | empty (423 B) | nothing banked |

**Row 2 — the row the program's C1/C14/C15 claims live on — has no full-scale `after` arm at all.**
Both 285-item attempts ended `exit=1` at the same stage (`throughput_before`, with the `before` arm's
columns banked and no `after` member ever loaded). For **`mi1` the cause is verified from its log**:

```
File "/opt/pg/repo/infra/pg/matrix_forward.py", line 227, in continuation_logprobs
AssertionError: cloze prompt not [shared|sep] (pair 0): lcp=268 lcs=2 |prompt|=269
  ... via matrix_behaviour.run_member :528 -> _o_column :423 -> cand_column :299
[pipeline] ABORT — step 2_beh failed rc=1
```

That is the O-column cloze-locator defect fixed at `aaa5b42e` / merged `f90a9691`, i.e. already
repaired at HEAD. **For `af90` I could not confirm the same cause**: its uploaded `job.log` ends
mid-sentence with no traceback (the upload was cut off), so all that is established there is
`pipeline_status.json` `state: failed, returncode: 1` on the same `--cols …,O,…` invocation at the same
stage. Same symptom and same launch args; identical cause is likely but *not* verified. Either way the
row-2 full-scale numbers are one re-run away, and that re-run does not need the O column at all.

So the table below is the whole of it: **two full-scale install rows and one smoke.**

Consistent with that, `results/mendeleev_verdicts.json` currently contains **no install-row split
verdict at all** — every `H_split` record in it belongs to `ctrl-g1` or `ctrl-g2`. (Those also serve as
a cross-check on this analysis: the banked `ctrl-g2` discovery record reads
`S=-0.2779456193353475, K=-0.2709163346613544, d=-0.007029284673993108`, and the recomputation here
reproduces all three to every digit, so the pipeline reproduction below is faithful.)

## 1. Side by side: banked (off the shell) versus recomputed (off `before-text`)

`banked` = `margin_lost(before_shell → after)`, exactly what `lost_stage` writes.
`offshell` = the same rule with the healthy arm swapped to `before-text`.
`shell_alone` = `margin_lost(before-text → before_shell)`: the model is held CONSTANT and only the
measurement shell changes. That row is the audit's manufactured effect, quantified per row.
Split bar = `(S−K) ≥ 0.30`; full `H_split` additionally needs `S_lost ≥ 0.6 ∧ K_lost ≤ 0.5 ∧ CI-low > 0`.

### row 1a — gemma-2b → PaliGemma-1-3b (n = 285)

| half | contrast | S_lost | K_lost | S−K | CI-lo | clears 0.30? | verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| discovery | banked | VOID | VOID | VOID | −0.174 | **VOID** | VOID-low-margin (S+K) |
| discovery | offshell | 0.8930 | 0.5118 | **0.3812** | −0.126 | **YES** | H_split INDETERMINATE |
| discovery | shell_alone | 0.6326 | 0.6825 | −0.0499 | −0.572 | no | H_split KILLED |
| confirmation | banked | VOID | VOID | VOID | −1.087 | **VOID** | VOID-low-margin (S+K) |
| confirmation | offshell | 0.9507 | VOID | VOID | −0.043 | **VOID** | VOID-low-margin (K) |
| confirmation | shell_alone | 0.7892 | VOID | VOID | +0.083 | VOID | VOID-low-margin |

**Row 1a has never produced a scoreable split verdict.** Through the shell the healthy arm sits at
0.319/0.291 (S) and 0.309/0.372 (K) — above-floor margins of 0.069, 0.041, 0.059, 0.122, all *below*
`MIN_HEALTHY_MARGIN = 0.15`, so `margin_lost` stamps VOID-low-margin and `split_verdict` refuses the
input. Removing the shell rescues discovery (margins 0.189 / 0.185) and the gap clears 0.30 at 0.3812;
confirmation stays VOID because the off-shell K margin is 0.1465 — **exactly 1.00 item under the bar.**

### row 2-10B — gemma-2-9b → PaliGemma-2-10b (n = 285)

| half | contrast | S_lost | K_lost | S−K | CI-lo | clears 0.30? | verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| discovery | banked | 0.5996 | −0.0268 | **0.6264** | +0.397 | **YES** | H_split INDETERMINATE |
| discovery | offshell | 0.6588 | 0.1813 | **0.4775** | +0.297 | **YES** | **H_split** |
| discovery | shell_alone | 0.1479 | 0.2027 | −0.0548 | −0.203 | no | H_split KILLED |
| confirmation | banked | 0.7072 | 0.0162 | **0.6910** | +0.414 | **YES** | **H_split** |
| confirmation | offshell | 0.7135 | 0.2477 | **0.4658** | +0.240 | **YES** | **H_split** |
| confirmation | shell_alone | 0.0216 | 0.2353 | −0.2137 | −0.401 | no | H_split KILLED |

**This is the row where the effect survives.** The gap shrinks by ~25–33 % (0.626 → 0.478;
0.691 → 0.466) but clears the 0.30 bar on both halves with CI-low well clear of 0. Discovery actually
*improves*: banked it is INDETERMINATE because `S_lost = 0.5996` misses the `≥ 0.6` conjunct; off the
shell `S_lost = 0.6588` and the verdict becomes `H_split`.

### row 2 — gemma-2-2b → PaliGemma-2-3b (SMOKE, n = 57)

| half | contrast | S_lost | K_lost | S−K | CI-lo | clears 0.30? | verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| discovery | banked | 0.5128 | 0.4255 | 0.0873 | −1.106 | no | H_split KILLED |
| discovery | offshell | 0.7467 | 0.5970 | 0.1497 | −0.635 | no | H_split KILLED |
| discovery | shell_alone | 0.4800 | 0.2985 | **0.1815** | −0.450 | no | H_split INDETERMINATE |
| confirmation | banked | 1.0000 | 0.7660 | 0.2340 | −0.356 | no | H_split INDETERMINATE |
| confirmation | offshell | 1.0000 | 0.7843 | 0.2157 | −0.366 | no | H_split INDETERMINATE |
| confirmation | shell_alone | 0.4507 | 0.0784 | **0.3723** | −0.267 | **YES** | H_split INDETERMINATE |

The audit's numbers reproduce exactly (0.480/0.451 vs 0.299/0.078; gaps 0.181 and 0.372). Note what
the full table adds: on this record **the manufactured gap is LARGER than the real one** — the shell
alone makes 0.181/0.372 while the actual banked before→after contrast makes only 0.087/0.234. Neither
clears the split bar under any arm. There is no row-2 headline here to defend or to lose.

### The manufacturing mechanism does not generalise

The shell-alone gap is **+0.181 / +0.372** on the row-2 smoke, but **−0.050 / VOID** on row 1a and
**−0.055 / −0.214** on row 2-10B. On the two full-scale rows the blank-image shell damages the *cloze*
readout as much as or more than the letter readout, so it cannot be the source of a letter-versus-content
split there. The confound is real and severe on the record it was found on; it is not a general
generator of the effect.

## 2. Answer: how much of the letter-versus-content effect survives

**On the one full-scale install row where the instrument is healthy (2-10B), the effect survives the
removal of the shell: the S−K gap falls from 0.626/0.691 to 0.478/0.466, still clears the 0.30 bar on
both halves with CI-low > 0, and discovery is upgraded from INDETERMINATE to `H_split`; on row 1a
nothing survives because nothing was ever scoreable, and on row 2 nothing survives because the only
banked `after` arm is a 57-item smoke on which no arm clears the bar.**

Two qualifications that belong in the same breath (§4 and §5 below): the surviving `H_split` holds on
the *scored* letter surface and drops to INDETERMINATE on the *native* one, and row 2-10B's
confirmation half is `VOID-tokenizer` under the current gate.

## 3. The chimera, and whether a cleaner arm exists

`matrix_models.install_decoder` (`:282`, used at `:405-418`) builds the install-row `before` arm as the
**VLM shell with the base decoder swapped in but the fine-tuned `embed_tokens` and `lm_head` kept**
("KEEP the shell's embed/head"). So the arm the pipeline calls healthy is a chimera: base decoder,
*fine-tuned readout head*, blank-image forward.

**What that does to the contrast.** The install hop's damage is the object of study, and the readout
head is part of what the install changed. Holding the head fixed at its *post-install* value in both
arms subtracts the head's contribution from the measured difference. The contrast is therefore not
"healthy versus damaged", it is "healthy-decoder-through-damaged-head versus damaged-decoder-through-
damaged-head" — a decoder-only difference, with the head's damage silently charged to the baseline.
Because the letter readout S is exactly the readout the head is expected to move, this biases S_lost
*downward*, and the direction is visible in the data: on 2-10B discovery the banked S_lost is 0.5996
and the off-shell value is 0.6588; on row 1a it is the difference between VOID and 0.8930.

The row-1a tokenizer statistics show how far this goes. On the chimera arm
`argmax_in_letters_frac = 0.000` on the scored surface and `native_argmax_frac = 0.007 / 0.000` on the
other — **the "healthy" arm essentially never emits any of the four letter tokens as its full-vocab
argmax on either surface**, while the real after-model does so on 94 % / 93 % of items. Row 1a's banked
S "accuracy" of 0.319 is a four-way ranking over tokens the model does not produce. This is the same
instrument failure recorded as the 2026-09-03 alarm, still live on row 1a.

**Is a cleaner arm already banked? Yes — `before-text`.** `load_pair` builds it as the *pure* base LM
(`r["before"]` repo) with its own tokenizer, its own embed/head, on a plain text forward. It is the
only banked arm in which the healthy model is judged through an undamaged readout head, and it is the
arm this recompute uses. Its cost must be stated: it changes the forward *and* the head at once, so
`before-text → after` conflates install damage with the shell and the head, in the opposite direction
to the banked contrast. The two contrasts bracket the truth; there is no banked arm that isolates one
factor (no "base decoder + base head + shell" and no "VLM decoder + base head" member exists).

A second, genuinely shell-free reference **is** banked and is worth using as the null: `ctrl-g2`
(gemma-2-2b → gemma-2-2b-it), the spec's designated benign baseline for install rows, runs both arms
on a text forward with no chimera and no blank image. It gives `S_lost −0.2779 / −0.1448`,
`K_lost −0.2709 / +0.0165`, gaps **−0.007 and −0.161**, `H_split KILLED` on both halves. Row 5
(gemma-3-4b pt→it) likewise: gaps +0.030 / −0.086, KILLED. A benign tune measured with no shell
manufactures no letter-versus-content gap. The K column's own licence also holds: row 5c
(content destroyed) gives `K_lost` 0.9775 / 1.0000 and `k_positive_control` returns **VALID**.

## 4. Unstable ratios: which S_lost is a ratio you cannot lean on

`margin_lost` divides by the healthy above-floor margin, so the ratio's stability is set by how far
that margin sits above `MIN_HEALTHY_MARGIN = 0.15`. Distances in items of the readout:

| row | half | arm | healthy S margin | slack over the 0.15 bar | S_lost | swing per ±1 item |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **2 (smoke)** | discovery | before | **0.1711** | **+0.0211 = 1.2 items** | 0.5128 | **±0.101** |
| **2 (smoke)** | confirmation | before | **0.1711** | **+0.0211 = 1.2 items** | 1.0000 (clipped) | — |
| 1a | discovery | before | 0.0693 | −23.0 items | VOID | — |
| 1a | confirmation | before | 0.0412 | −31.0 items | VOID | — |
| 1a | discovery | before-text | 0.1886 | +11.0 items | 0.8930 | ±0.004 |
| 2-10B | all | before / before-text | 0.4447–0.5219 | +84 to +106 items | 0.5996–0.7135 | ±0.005 |

**Yes — the row-2 smoke's shelled S_lost is an unstable ratio, and it is the exact cell the audit
quotes.** Its healthy margin of 0.1711 is 1.2 items above the VOID bar: two MMLU items going the other
way on the healthy arm would VOID the cell outright, and one item moves S_lost by 0.101 — larger than
the entire banked S−K gap of 0.0873 on that half. Its K margin (0.2061, 3.2 items) is the more stable
of the two, which by itself inflates S_lost relative to K_lost. Off the shell the same cell has 10.2
items of slack and a ±0.027 swing. Row 1a's shelled margins are not unstable — they are already past
the bar, so no S_lost exists there. Row 2-10B is stable on every arm and half.

## 5. Cells sitting on a gate boundary (within one item, either way)

| cell | gate | value | distance |
| --- | --- | --- | --- |
| **2-10B / discovery / banked** | `S_lost ≥ 0.6` | 0.5996 | **fails by 0.05 items** |
| **ctrl-g1 / after / discovery** | K-null `≤ 0.30` | 0.2982 | **passes by 0.50 items** (both `op24` and `w1t1`) |
| **1a / discovery / offshell** | `K_lost ≤ 0.5` | 0.5118 | **fails by 0.63 items** |
| **2 (smoke) / confirmation / banked** | `(S−K) ≥ 0.30` | 0.2340 | fails by 0.64 items |
| **2 (smoke) / discovery / banked** | `S_lost ≥ 0.6` | 0.5128 | fails by 0.85 items |
| **2 (smoke) / discovery / banked** | `K_lost ≤ 0.5` | 0.4255 | passes by 0.87 items |
| **1a / confirmation / offshell** | K margin ≥ 0.15 | 0.1465 | **fails by 1.00 item** |
| 1b-pi0 / after-pg1 / confirmation | K-null ≤ 0.30 | 0.2947 | passes by 1.50 items |
| 2-10B / after / discovery | K-null ≤ 0.30 | 0.2912 | passes by 2.50 items |

The two that change a conclusion: **2-10B discovery banked** is INDETERMINATE rather than `H_split`
because of five hundredths of one item, and **ctrl-g1's** entire K column — the row the spec forbids as
an install baseline but which still anchors the benign comparison — rests on half an item. `ctrl-g1`'s
confirmation half is separately `VOID-low-margin` with a K margin of 0.1465, again one item under.

## 6. Two further defects found while doing this

**(a) `k_shell_parity` fires almost everywhere and is read by nothing.** The gate written for exactly
this confound (§6.5, D15: healthy text-only and shell readouts must agree to |Δ| ≤ 0.05) returns
`VOID-shell` on **5 of 6** install-row S cells and **4 of 6** K cells:

| row | half | S | K | \|ΔS\| | \|ΔK\| |
| --- | --- | --- | --- | ---: | ---: |
| 1a | discovery | VOID-shell | VOID-shell | 0.1193 | 0.1263 |
| 1a | confirmation | VOID-shell | VALID | 0.1544 | 0.0246 |
| 2-10B | discovery | VOID-shell | VOID-shell | 0.0772 | 0.0667 |
| 2-10B | confirmation | VALID | VOID-shell | 0.0105 | 0.0667 |
| 2 (smoke) | discovery | VOID-shell | VOID-shell | 0.1579 | 0.0877 |
| 2 (smoke) | confirmation | VOID-shell | VALID | 0.1404 | 0.0175 |

`lost_stage` never consults it, and `matrix_verdicts._split` only copies it onto the record
(`:488-489`). This is an instance of the deviation the lead recorded at HEAD (`38c4a0a0`, "validity
gates computed and read by nothing") — this file supplies the install-row count and the magnitudes.

**(b) The result is surface-dependent, and the surviving cell is the one that moves.** Repeating the
whole recompute on the banked `S-native` surface:

| row | half | arm | scored S_lost → verdict | native S_lost → verdict |
| --- | --- | --- | --- | --- |
| 2-10B | discovery | before-text | 0.6588 → **H_split** | 0.5142 → INDETERMINATE |
| 2-10B | confirmation | before-text | 0.7135 → **H_split** | 0.5941 → INDETERMINATE |
| 2-10B | discovery | before | 0.5996 → INDET | 0.4520 → INDETERMINATE |
| 1a | discovery | before-text | 0.8930 → INDET | 0.8372 → INDETERMINATE |

The S−K gap clears 0.30 on both surfaces (2-10B: 0.478/0.333 discovery, 0.466/0.346 confirmation), but
the `S_lost ≥ 0.6` conjunct does not, so **the only surviving `H_split` in the program depends on which
letter surface is scored.** Re-applying the current `tokenizer_gate` offline compounds this: row 1a is
`VOID-tokenizer` on both halves ("off-format on every scored surface", and the banked record carries no
tokenizer verdict at all), 2-10B confirmation is `VOID-tokenizer` (|Δacc| = 0.035 > 0.03), and the
row-2 smoke is VOID on both. **`2-10B / discovery` is the only install-row half-cell whose S column
passes the current tokenizer gate** — and it is also the cell that misses `S_lost ≥ 0.6` by 0.05 items
when read through the shell and clears it by 8.75 items when read off `before-text`.

**(c) The parity member banks no tokenizer statistics.** `_run_parity_member` calls `FR.S` and `FR.K`
but never `FR.tokenizer_gate_stats`, so `gates.tokenizer_stats` holds only `before` and `after`. The
off-shell healthy arm used throughout this file therefore has **no format gate of its own**. Adding one
costs nothing — the model is already resident.

## 7. TASK 2 — the row-2 `--preflight-c1` reproduction

**It has been run, at smoke scale, and it passed.** The banked local record
`mdl_metrics/2_beh_smoke/metrics.json` carries a completed `preflight_c1` stage:

| vector | agree | \|Δacc\| | pass |
| --- | ---: | ---: | --- |
| S_before | 1.000 | 0.000 | true |
| S_after | 1.000 | 0.000 | true |
| K_before | 1.000 | 0.000 | true |
| K_after | 1.000 | 0.000 | true |

`n_ref = 285`, `n_compared = 57`. So the C1 per-item S **and** K vectors reproduce exactly on the 57
smoke items, against `MC.preflight_match`'s bars of ≥ 0.99 agreement and |Δacc| ≤ 0.01. Perfect 1.000
agreement on all four is worth flagging rather than celebrating — `preflight_match` tolerates 1 % drift
precisely because bf16 is not bit-stable across instance types, so exact agreement on four independent
vectors is a stronger result than the rule expects, and the honest reading is that it is consistent
with a faithful harness but has only 57 items behind it.

**The full-scale (n = 285) reproduction has never completed**, because both 285-item row-2 jobs died in
the O column (§0) before reaching the `after` member.

**Launch attempted, currently blocked on capacity/quota.** Offline gate first:
`/opt/homebrew/bin/python3 -m infra.aws_pg.jobs.matrix_behaviour --dryrun` → **PASS**. Then, under its
own S3 prefix and *not* as a roster cell:

```
./infra/aws_pg/pg run infra.aws_pg.jobs.matrix_behaviour \
  --args " --row 2 --cols S,K --halves discovery \
           --preflight-c1 /opt/pg/repo/studies/lineage/cross-lineage/results/carrel_metrics.json" \
  --type g6e.2xlarge \
  --weights models--google--gemma-2-2b,models--google--paligemma2-3b-pt-224 \
  --s3-prefix results/mdl/shellconfound/2_preflight_c1/pf1 \
  --budget-min 150 --json --detach
```

`--cols S,K` is what makes this cheap *and* is what avoids the O-column defect that killed `mi1`;
`preflight_c1` needs only S/K on discovery, so nothing is given up.

**It did not get a slot, and no instance was launched.** The first attempt returned
`InsufficientInstanceCapacity` (the L40S pool is dry — expected, not a defect); every attempt after
that returned `VcpuLimitExceeded`. The launcher's own accounting says why, and it is worth recording
because `pg ps` disagrees with it:

```
scripts/matrix_launch.free_slots()
  G-quota states counted [pending/running/shutting-down/stopping]
    -> running: 3x (24 vCPU), shutting-down: 1x (8 vCPU)
  free_slots -> (0, 32, 4)          # 0 free vCPU of 32, 4 instances holding
```

`pg ps` lists only pending+running, so it showed three instances (24 vCPU, "one slot free") while a
fourth still held 8 vCPU in `shutting-down` — the exact miscount `free_slots`'s own docstring warns
about. The quota stayed saturated for the whole window: each time an instance self-terminated, the
roster agent's `fill` took the freed slot within a minute (`i-0a805a806929a54b5` →
`i-09c5e80b5dcdfcfe6`). The launcher refuses rather than displacing, which is correct; the retry was
stopped rather than raced against the roster, and `results/mdl/shellconfound/2_preflight_c1/pf1` is
empty. The command above is verified against the current code and ready to fire the moment a slot is
free — the only remaining requirement is a free G slot.

## 8. What the lead should decide

1. **Re-run row 2 full-scale.** It is the row every C1/C14/C15 claim rests on and it has no `after` arm
   at 285 items. The blocking defect is already fixed at HEAD; `--cols` can route around it entirely.
2. **Wire the gates.** `k_shell_parity` alone would have VOIDed 5 of 6 install-row S cells before any
   split verdict was computed. This is the lead's own `38c4a0a0` deviation, quantified.
3. **Decide the healthy arm on install rows.** Neither banked arm is clean: `before` is a chimera judged
   through the damaged head, `before-text` changes head and forward together. If a decision rests on
   S_lost, a "base decoder + base head + blank-image shell" member is the missing arm and it is one
   `load_pair` branch away.
4. **Pick the letter surface before unblinding anything else.** The single surviving `H_split` in the
   program flips to INDETERMINATE on the other banked surface. Choosing after seeing both is
   result-shopping; the choice should be frozen on the healthy arm's format statistics alone.
