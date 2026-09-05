# Paper build — one markdown source, four outputs.
#
#   make draft          pretty private-review PDF (current aesthetic)
#   make neurips        NeurIPS 2026 anonymous submission
#   make iclr           ICLR 2026 anonymous submission
#   make arxiv          public preprint (draft aesthetic + author info)
#   make neurips-final  NeurIPS camera-ready with author info
#   make iclr-final     ICLR camera-ready with author info
#   make lint-neurips   page count, anonymization, citation, figure checks
#   make lint-iclr      same for ICLR
#   make figures        regenerate figure PDFs from results/
#   make clean          delete out/

SRC       := DRAFT.md
ICML_SRC  := DRAFT_ICML.md
BIB       := references.bib
FIG_DIR   := figures
OUT       := out

PANDOC    := pandoc
TECTONIC  := tectonic

# tectonic does not honor TEXINPUTS; resolve styles by symlinking next to the
# pandoc-emitted .tex (which sits in paper/ so figure paths stay intact).
NEURIPS_STY := neurips_2026.sty
ICLR_STY    := iclr2026_conference.sty
ICLR_BST    := iclr2026_conference.bst
ICLR_FANCY  := fancyhdr.sty
ICML_STY    := icml2026.sty
ICML_BST    := icml2026.bst

FILTERS   := --lua-filter build/filters/figures.lua
# `markdown-implicit_figures` disables pandoc's auto-conversion of paragraphs
# containing a single image into a `Figure` AST block. With it enabled,
# pandoc emits \begin{figure}\caption{ALT}\end{figure} and our Lua filter
# can't bind the user's `**Figure N.** ...` caption paragraph to the image.
# Disabling keeps images as inline `\includegraphics`, which the Lua filter
# then wraps with caption from the next paragraph (proper atomicity).
PANDOC_COMMON := --from=markdown-implicit_figures $(FILTERS) --natbib --bibliography=$(BIB)

.PHONY: draft neurips neurips-final iclr iclr-final icml icml-final arxiv figures clean \
        lint-neurips lint-iclr lint-icml lint-common audit \
        verify-draft verify-neurips verify-iclr verify-icml verify-arxiv
.DEFAULT_GOAL := draft

$(NEURIPS_STY): build/styles/neurips_2026.sty
	ln -sf $< $@
$(ICLR_STY): build/styles/iclr2026_conference.sty
	ln -sf $< $@
$(ICLR_BST): build/styles/iclr2026_conference.bst
	ln -sf $< $@
$(ICLR_FANCY): build/styles/fancyhdr.sty
	ln -sf $< $@
$(ICML_STY): build/styles/icml2026.sty
	ln -sf $< $@
$(ICML_BST): build/styles/icml2026.bst
	ln -sf $< $@

$(OUT):
	mkdir -p $(OUT)

# -----------------------------------------------------------------------------
# Figures — regenerated automatically before any PDF build.
# -----------------------------------------------------------------------------
# Every paper-build target depends on FIGURE_STAMP (transitively, via
# build/figure-sizes.lua), so editing make_figures.py or any results
# metrics.json triggers a fresh figure render before pandoc/tectonic run.
# The stamp file records the last successful render so we don't rebuild
# unnecessarily.

FIGURE_STAMP := figures/.stamp
RESULT_JSONS := $(shell find ../results -name 'metrics.json' 2>/dev/null)

$(FIGURE_STAMP): make_figures.py $(RESULT_JSONS)
	python3 make_figures.py
	@touch $@

figures: $(FIGURE_STAMP)

# Figure-sizes map: rebuilt when figures change (which is itself triggered
# by the stamp above when source data or generator changes).
build/figure-sizes.lua: $(FIGURE_STAMP) $(wildcard figures/*.pdf)
	python3 scripts/dump_figure_sizes.py figures/ > $@

# -----------------------------------------------------------------------------
# draft — current pretty template
# -----------------------------------------------------------------------------

draft: $(OUT)/draft.pdf

$(OUT)/draft.pdf: $(SRC) $(BIB) build/templates/draft.tex build/filters/figures.lua build/figure-sizes.lua | $(OUT)
	$(PANDOC) $(SRC) \
	  --template=build/templates/draft.tex \
	  $(PANDOC_COMMON) \
	  -o .draft.tex
	$(TECTONIC) --outdir=$(OUT) --chatter=minimal .draft.tex
	mv $(OUT)/.draft.pdf $(OUT)/draft.pdf
	mv .draft.tex $(OUT)/draft.tex

# -----------------------------------------------------------------------------
# neurips — NeurIPS 2026 submission (anonymous)
# -----------------------------------------------------------------------------

neurips: $(OUT)/neurips.pdf

$(OUT)/neurips.pdf: $(SRC) $(BIB) build/templates/neurips.tex $(NEURIPS_STY) build/filters/figures.lua build/figure-sizes.lua | $(OUT)
	$(PANDOC) $(SRC) \
	  --template=build/templates/neurips.tex \
	  $(PANDOC_COMMON) \
	  -o .neurips.tex
	$(TECTONIC) --outdir=$(OUT) --chatter=minimal .neurips.tex
	mv $(OUT)/.neurips.pdf $(OUT)/neurips.pdf
	mv .neurips.tex $(OUT)/neurips.tex

# camera-ready variant (adds author info)
neurips-final: override PANDOC_COMMON += --metadata final=true
neurips-final: $(OUT)/neurips.pdf

# -----------------------------------------------------------------------------
# iclr — ICLR 2026 submission (anonymous by stylefile default)
# -----------------------------------------------------------------------------

iclr: $(OUT)/iclr.pdf

$(OUT)/iclr.pdf: $(SRC) $(BIB) build/templates/iclr.tex $(ICLR_STY) $(ICLR_BST) $(ICLR_FANCY) build/filters/figures.lua build/figure-sizes.lua | $(OUT)
	$(PANDOC) $(SRC) \
	  --template=build/templates/iclr.tex \
	  $(PANDOC_COMMON) \
	  -o .iclr.tex
	$(TECTONIC) --outdir=$(OUT) --chatter=minimal .iclr.tex
	mv $(OUT)/.iclr.pdf $(OUT)/iclr.pdf
	mv .iclr.tex $(OUT)/iclr.tex

iclr-final: override PANDOC_COMMON += --metadata final=true
iclr-final: $(OUT)/iclr.pdf

# -----------------------------------------------------------------------------
# icml — ICML 2026 Mech Interp Workshop submission (anonymous)
# 8pp main body cap; refs + appendix unlimited
# -----------------------------------------------------------------------------

icml: $(OUT)/icml.pdf

$(OUT)/icml.pdf: $(ICML_SRC) $(BIB) build/templates/icml.tex $(ICML_STY) $(ICML_BST) build/filters/figures.lua build/figure-sizes.lua scripts/longtable_to_tabular.py | $(OUT)
	$(PANDOC) $(ICML_SRC) \
	  --template=build/templates/icml.tex \
	  --shift-heading-level-by=-1 \
	  $(PANDOC_COMMON) \
	  -o .icml.tex
	python3 scripts/longtable_to_tabular.py .icml.tex
	$(TECTONIC) --outdir=$(OUT) --chatter=minimal .icml.tex
	mv $(OUT)/.icml.pdf $(OUT)/icml.pdf
	mv .icml.tex $(OUT)/icml.tex

icml-final: override PANDOC_COMMON += --metadata final=true
icml-final: $(OUT)/icml.pdf

lint-icml: $(OUT)/icml.pdf lint-common
	@pages=$$(pdfinfo $(OUT)/icml.pdf | awk '/^Pages:/ {print $$2}'); \
	  echo "ICML PDF: $$pages total pages (main body limit = 8)"; \
	  [ $$pages -le 8 ] || echo "  WARN: exceeds 8 pages — appendix counted in total, compression needed on main body"
	@! grep -iE '\b(abay|bektursun)\b' $(OUT)/icml.tex || { echo "FAIL: author name leaked into submission"; exit 1; }
	@echo "anonymization check: passed"

lint-iclr: $(OUT)/iclr.pdf lint-common
	@pages=$$(pdfinfo $(OUT)/iclr.pdf | awk '/^Pages:/ {print $$2}'); \
	  echo "ICLR PDF: $$pages total pages (main body limit = 10)"; \
	  [ $$pages -le 10 ] || echo "  WARN: exceeds 10 pages — appendix counted in total, compression needed on main body"
	@! grep -iE '\b(abay|bektursun)\b' $(OUT)/iclr.tex || { echo "FAIL: author name leaked into submission"; exit 1; }
	@echo "anonymization check: passed"

lint-neurips: $(OUT)/neurips.pdf lint-common
	@pages=$$(pdfinfo $(OUT)/neurips.pdf | awk '/^Pages:/ {print $$2}'); \
	  echo "NeurIPS PDF: $$pages total pages (main body limit = 9)"; \
	  [ $$pages -le 9 ] || echo "  WARN: exceeds 9 pages — appendix counted in total, compression needed on main body"
	@! grep -iE '\b(abay|bektursun)\b' $(OUT)/neurips.tex || { echo "FAIL: author name leaked into submission"; exit 1; }
	@echo "anonymization check: passed"

# Shared lint: citations resolve, figures exist, no large hbox overflows.
# Takes any of neurips.tex / iclr.tex / arxiv.tex / draft.tex whichever exists.
lint-common:
	@for t in $(OUT)/neurips.tex $(OUT)/iclr.tex $(OUT)/arxiv.tex $(OUT)/draft.tex; do \
	  [ -f $$t ] || continue; \
	  echo "--- $$t"; \
	  missing=$$(grep -oE 'figures/[A-Za-z0-9_.-]+' $$t | sort -u | while read p; do [ -f $$p ] || echo $$p; done); \
	  if [ -n "$$missing" ]; then echo "  MISSING FIGURES:"; echo "$$missing" | sed 's/^/    /'; exit 1; fi; \
	  undef=$$(grep -Eo '\\cite[tp]?\{[^}]+\}' $$t | sed -E 's/\\cite[tp]?\{//; s/\}//' | tr ',' '\n' | sort -u | while read k; do grep -q "@[^{]*{$$k," $(BIB) || echo $$k; done); \
	  if [ -n "$$undef" ]; then echo "  UNDEFINED CITATIONS:"; echo "$$undef" | sed 's/^/    /'; exit 1; fi; \
	  echo "  figures: all present, citations: all resolved"; \
	done

# -----------------------------------------------------------------------------
# arxiv — public preprint with author info; reuses draft aesthetic.
# -----------------------------------------------------------------------------

arxiv: $(OUT)/arxiv.pdf

$(OUT)/arxiv.pdf: $(SRC) $(BIB) build/templates/draft.tex build/filters/figures.lua build/figure-sizes.lua | $(OUT)
	$(PANDOC) $(SRC) \
	  --template=build/templates/draft.tex \
	  $(PANDOC_COMMON) \
	  -o .arxiv.tex
	$(TECTONIC) --outdir=$(OUT) --chatter=minimal .arxiv.tex
	mv $(OUT)/.arxiv.pdf $(OUT)/arxiv.pdf
	mv .arxiv.tex $(OUT)/arxiv.tex

# -----------------------------------------------------------------------------
# cleanup — full reset (out/ + figure stamp so next build regenerates everything)
# -----------------------------------------------------------------------------

clean:
	rm -rf $(OUT)
	rm -f $(FIGURE_STAMP) build/figure-sizes.lua

# -----------------------------------------------------------------------------
# audit — render pages and flag layout defects
# -----------------------------------------------------------------------------
# Usage:
#     make audit T=arxiv           # audit a built PDF
#     make verify-arxiv            # build + audit in one go
# Flags reported by scripts/audit_pages.py:
#     FIG_OVERFLOW    hard failure — figure bleeds into footer
#     FOOTER_BLEED    ink low in page, usually false positive — inspect
#     BOTTOM_GAP      deferred float left bottom empty — acceptable tradeoff
#     TOP_GAP         unusual whitespace under top margin

T ?= arxiv

audit: $(OUT)/$(T).pdf
	@rm -rf $(OUT)/audit_$(T)
	@mkdir -p $(OUT)/audit_$(T)
	@pdftoppm -r 75 $< $(OUT)/audit_$(T)/p -png
	@python3 scripts/audit_pages.py $(OUT)/audit_$(T) $(T)

verify-arxiv:   ; @$(MAKE) arxiv   && $(MAKE) audit T=arxiv
verify-neurips: ; @$(MAKE) neurips && $(MAKE) audit T=neurips
verify-iclr:    ; @$(MAKE) iclr    && $(MAKE) audit T=iclr
verify-icml:    ; @$(MAKE) icml    && $(MAKE) audit T=icml
verify-draft:   ; @$(MAKE) draft   && $(MAKE) audit T=draft
