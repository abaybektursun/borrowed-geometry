# Completeness audit of `WEIGHT_DELTA_TOOL_INDEX.md` — divide and conquer

**Premise:** a single agent context is unreliable, and the merged index carries *two*
completeness claims (enumerative and taxonomic) that were each produced by one context.
This audit attacks both from disjoint angles, with mandates that overlap nowhere and cover
every known failure surface.

**Rule for every agent:** read-only text inspection on this laptop (control plane only).
No training, model loading, downloads, docker, or heavy compute.

## What we already know is missing (this is what the audit must close)

1. **`R_md_part_1`** — 122 research documents enumerated but never swept.
2. **The universe definition was never justified.** The sweep enumerated `.py` + `.md` only.
   Never enumerated anywhere: **78 shell scripts**, **18 `backup/*.py`**, `figures/*.py`,
   `papers/*.py`, **7 R/Julia/C++ files**, **4 frozen JSON specs** in `jobs/`.
3. **The anti-miss net was built but never pulled.** 1,371 measurement stems were extracted
   from 7,961 JSON result keys and never reconciled against the indexed instruments.
4. **209 PARALLAX files were classified pure-infrastructure by grep**, not by reading.
5. **Literature families L4, L6–L13 were inherited**, not verified at formula level.

## Wave A — discovery gaps (populations never looked at)

| Agent | Mandate | Files |
|---|---|---|
| A1 | The unswept research-document slice | 122 |
| A2 | Unenumerated code: `backup/`, `figures/`, `papers/`, R/Julia/C++, frozen JSON specs | ~31 |
| A3 | All shell scripts — do any encode a gate, threshold, selection rule, or measurement? | 78 |

## Wave B — pull the anti-miss net

| Agent | Mandate |
|---|---|
| B1 | **JSON-key reconciliation.** Map every measurement stem to an indexed instrument or an explicit non-measurement. Unexplained families = instruments the sweep missed. This is the decisive completeness test. |
| B2 | Re-audit the 209 PARALLAX files skipped as infrastructure, by reading rather than grep. |

## Wave C — verify the inherited literature at formula level

| Agent | Families |
|---|---|
| C1 | L4 continual/forgetting · L6 editing/unlearning · L7 function/representation drift |
| C2 | L8 gradient/optimizer dynamics · L9 data attribution/memorization · L11 information geometry |
| C3 | L10 compression/pruning/quantization · L12 causal mechanistic · L13 statistics/nulls |

Each: confirm the arXiv ID resolves and the title matches; confirm the stated formula against
the paper; separate rows genuinely extracted from a paper from rows that are `INDEX-DERIVED`
closure proposals; flag any claim that inverts or overstates its source.

## Wave D — adversarial completeness

| Agent | Mandate |
|---|---|
| D1 | **Taxonomy red-team.** Given classes A–K, name observables about ΔW that have *no home*. Attack the closure audit rather than reuse it. |
| D2 | **Dedup + collision audit** over Part I: same instrument under different names, and different instruments under one name, beyond the 10 already registered. |

## Success condition

Every agent returns either additions with `file:line` / paper sources, or an explicit
"nothing found, N/N covered". The index is updated with what they find, and any claim they
refute is corrected in place rather than smoothed over.
