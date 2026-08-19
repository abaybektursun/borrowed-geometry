# infra/paper — the paper-writing pipeline

Standardized from `ntm/paper` (the Borrowed Geometry preprint build). One markdown
source, venue-quality PDFs, deterministic figures, lint gates.

## Layout

```
infra/paper/
  paper.mk         parameterized Makefile — include from each paper dir
  templates/       draft.tex (house preprint aesthetic) + neurips/iclr/icml
  styles/          venue .sty/.bst files
  filters/         figures.lua — atomic figure+caption placement (\needspace + [H])
  scripts/         audit_pages.py · dump_figure_sizes.py · longtable_to_tabular.py · figstyle.py
papers/<slug>/
  Makefile         3 lines: set vars, include ../../infra/paper/paper.mk
  DRAFT.md         pandoc markdown; metadata block: title/author/date/abstract/status
  references.bib   natbib bibliography
  make_figures.py  regenerates figures/*.pdf from result artifacts (optional)
  figures/ out/    generated
```

## Starting a new paper

```bash
mkdir -p papers/<slug>/figures && cd papers/<slug>
printf 'SRC := DRAFT.md\ninclude ../../infra/paper/paper.mk\n' > Makefile
# write DRAFT.md + references.bib, then:
make draft && make audit T=draft
```

## The gates (what "standardized" means)

- **`make arxiv` refuses draft-register markers** (`lint-provenance`): `†` (number not
  re-derived at artifact), `[?]` (citation ID unverified), `TODO`/`XXX`, `pre-gate`.
  A draft builds with them; a public PDF cannot.
- **`lint-<venue>`**: page limits, author-name anonymization, every citation resolves
  in the .bib, every referenced figure exists on disk.
- **`make audit T=<target>`**: renders pages at 75 dpi and flags FIG_OVERFLOW /
  FOOTER_BLEED / BOTTOM_GAP / TOP_GAP.
- **Figures regenerate from artifacts**: set `FIGURES_SCRIPT`/`RESULT_DEPS` in the
  paper Makefile; editing the generator or any result JSON triggers a re-render
  before the PDF builds. Use `figstyle.py` (text-width sizing, Okabe-Ito palette,
  provenance footer with artifact paths + repo SHA on every figure).

## House aesthetic (templates/draft.tex)

Times-like text (newtx), sans headings in a single accent hue (override per paper
with metadata `accent-color: RRGGBB`), accent-tied citation/link colors, a
`resultbox` environment for headline results (raw LaTeX in the markdown), and a
status footer driven by metadata `status:` — the draft register travels on every
page until the provenance gate clears.

## Why LaTeX (checked 2026-08)

arXiv compiles TeX source server-side and derives the accessible HTML rendering
from it (LaTeXML); Typst source is not supported. Upload `out/arxiv.tex` +
`figures/` + the .bib — never a bare PDF from this pipeline.
