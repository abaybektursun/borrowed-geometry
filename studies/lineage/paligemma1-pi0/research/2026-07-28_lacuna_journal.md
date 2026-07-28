# LACUNA — execution journal (live)

Spec: `2026-07-27_lacuna_program_spec.md` (sha256 `9964d5d6…`), frozen 2026-07-28T00:12:34Z on
`science/lacuna` @ `c97f7b2`, tag `lacuna-freeze-program-2026-07-28`. Worktree
`../ntm-frozen-gemma-lacuna`. Compute: AWS `pg` (no Modal credits).

Numbers here are pointers to artifacts, never the authority. Every value in the eventual result doc
is recomputed from `out/metrics.json` on S3.

---

## 2026-07-27 → 28 · implementation + G0 + freeze

**Substrate audit before writing any code.** The safetensors *headers* of `lerobot/pi0_base`,
`lerobot/pi05_base` and `google/paligemma-3b-pt-224` were read by HTTP range request (no weights
downloaded, control plane only). That single step decided the whole shell design and caught a
sizing trap:

| repo | paligemma-side inventory |
|---|---|
| pi0 @`25c379b` | vision_tower **437** · multi_modal_projector **2** · language_model **163** · `paligemma.lm_head` **[257152, 2048]** · (+ gemma_expert, action heads) |
| pi05 @`7de6639` | identical paligemma-side layout |
| PG1 @`35e4f46` | vision_tower 437 · projector 2 · language_model 163 · `embed_tokens` **[257216, 2048]** |

The 64-row gap is not padding-only: PaliGemma's `<image>` placeholder id **257152** lives inside
it. Resizing the shell down to the policy's head width — the obvious implementation — would delete
the image placeholder and silently break the multimodal forward. AMENDMENT-A2 writes the policy
head into rows `[0:257152]` and keeps PG1's rows above, which are a placeholder (overwritten by
projected image features every forward) plus padding.

**G0 caught a defect in the frozen decision rule — before freezing.** The spec's §6.1-G0 mandates
replaying a known event: *"a synthetic 'policy ≈ null' row must emit `consumed`"*. It did not. The
rule as written was `consumed := upper95(S) < θ_null`, but θ_null (the 97.5th percentile of the S a
floor row scores against itself) is **smaller than S's own sampling half-width**, so a genuinely
at-floor row cleared it about half the time and read `partial`. `consumed` could not reliably fire.
Corrected pre-freeze as AMENDMENT-A5: the LABEL is now a band-membership statement about the point
estimate plus a retention-exclusion guard; the CONFIRMATORY standard (`p_above_band` on the
bootstrap draws, which is what enters BH) is untouched. This is the dry-run doing its job — the
defect was in the rule, not the data, and it would have under-reported exactly the outcome the
program's primary hypothesis turns on.

**Eleven pre-freeze amendments** are tabulated in spec §0.1 with the artifact that forced each and
the direction each is conservative in. The load-bearing ones: A1 (R6's ΔW is matched to the
**PG1→π0** hop — the spec named no hop, and R6 is the denominator of every S), A4 (STITCH-0 keeps
PG1's extended-vocab embedding, so **Δ_install is a lower bound**), A10 (below).

**A10 — a power problem read off an artifact, not discovered after the fact.**
`results/vlat/metrics.json` records PG1's MMLU-MCQ at **27.35** against a random-decoder floor of
**24.33**. With PG1 as the text CEILING the band is 3.0pp — far under G3's 15pp. The text ladder
therefore reports S against *both* PG1 (lineage denominator) and base gemma-2b (power denominator),
each with its own gate, and carries no confirmatory weight either way. **Registered expectation:
the 4A-cloze cell is probably power-limited on the MCQ axis; the cloze axis may have more range
(REPRICE's letter-vs-content dissociation).**

**G0 result (`results/lacuna_offline`, exit 0, green).** Sections A–E: the two mandated replays fire
correctly; every failure branch fires (under-powered G3, inverted G3, saturated θ_null, G5 on and
off, BH with a VOID member excluded from m, range-guard saturated *and* collapsed); the hash-parity
splitter partitions 4000 real md5 keys 50.4/49.6; `install_canon` raises on both an unknown key and
a shape mismatch; the matched-ΔW surgery reproduces its target Frobenius norm to 1e-4 and leaves
1-D norms at base; a planted rank-1 ΔW falls below the shape-matched srank band while 8 fresh
full-rank draws do not; all four battery tasks stream and their gray-128 twins are constant.

**Freeze.** 36/36 reuse-ledger entries machine-verified against the tree (`scripts/lacuna_freeze.py`
fails the freeze if any cited symbol has moved). Resolved SHAs banked in
`lacuna/freeze.json`.

**First jobs away (runbook §9 steps 3–5, launched 2026-07-28T00:1x UTC):**
`lacuna_a2_bytes` (CPU r7i.4xlarge — the curiosity-first free shot, byte-compare first),
`lacuna_preflight` (g6e.2xlarge — P1/P2/G2/G4/S1/S2), `lacuna_a2_geom` (g6e.2xlarge — 2d).
