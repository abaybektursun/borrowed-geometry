# Research dashboards — self-contained HTML, generated from banked artifacts

Two pages that present the lineage program's results visually. **This directory is the source of
truth**; any claude.ai artifact copies are disposable mirrors.

| page | what it shows | open |
|---|---|---|
| `lineage/lineage_map.html` | the lineage matrix (gemma-2b → PG1 → π0/π0.5), coverage, the no-predictor law, FT survival grids, robot-recipe contrast, sibling-chain lessons — 16 figures | any browser (fully self-contained, no network) |
| `geometry/geometry.html` | the geometry program (RATION→…→QUORUM→FULCRUM): 5-step intuition ladder, Loud⊥Stiff, the Quorum spectrum, the crown prediction + its causal kill, integrity record — 10 figures | same |

## Regenerate

```bash
cd lineage  && python3 parse_map.py && python3 regen.py     # -> lineage_map.html
cd geometry && python3 gen.py                                # -> geometry.html (gen_blocks.py = widget machinery, extracted once by make_blocks.py)
```

Pure Python 3 stdlib; no venv, no GPU, no network needed (data is committed under `*/data/`).

## Data provenance (`data_manifest.json`)

- `lineage/data/map_data.json` — parsed from `studies/lineage/MAP.md` on this branch by `parse_map.py`.
- `lineage/data/scatter.json` — per-FT weight movement × mean survival, derived from S3
  `plenum_agg_fc` + `plenum_census{,2,3}` (`AWS_PROFILE=fuelos`, bucket in the manifest).
- `geometry/data/crown_scatter.json` — per-capability Stiff-share × Quorum, derived from
  `quorum_verdict` + `quorum_arm0_merged`. **Verification check: this join reproduces the sealed
  Spearman ρ = 0.6538 (QUORUM R4) digit-for-digit** — rerun it if you rebuild the file.
- All other figure numbers are literals in the generators, each traced in its figure's provenance
  footer to a sealed result doc; they were extracted from those docs (never from index summaries)
  on 2026-07-31.

## Standards the pages follow

Plain language on the page (four defined terms max per page; jargon only in tooltips) · every
figure: finding-as-title, one-line how-to-read, hover tooltips with exact values + source, table
view where applicable, provenance footer · colorblind-validated palette in light AND dark themes
(the dataviz skill's reference palette; validated with its checker) · sibling-chain figures carry
the firewall tag ("verdict-level lesson") · killed hypotheses and caught errors are presented as
prominently as wins · no page-level horizontal scroll; wide content scrolls in its own container.

## History

Built 2026-07-31 (session: LACUNA/PLENUM closeout). Earlier iterations lived in a session
scratchpad and on claude.ai artifact URLs; migrated here so nothing is ephemeral.
