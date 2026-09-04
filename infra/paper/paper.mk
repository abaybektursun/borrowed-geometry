# infra/paper/paper.mk — shared paper-build pipeline (standardized from ntm/paper).
#
# Usage: a paper lives in its own directory with a 3-line Makefile:
#
#     SRC := DRAFT.md
#     include ../../infra/paper/paper.mk
#
# Source is pandoc markdown (metadata block: title/author/date/abstract),
# citations are natbib (\citep{key}) against $(BIB), figures are
# figures/*.pdf referenced with explicit width attributes.
#
# Targets:
#   make draft          pretty private-review PDF (default)
#   make arxiv          public preprint — GATED by lint-provenance
#   make neurips|iclr|icml        anonymous submissions (+ -final variants)
#   make lint-neurips|iclr|icml   page/anonymization/citation/figure checks
#   make lint-provenance          no †, [?], TODO, pre-gate markers in SRC
#   make audit T=draft            render pages, flag layout defects
#   make verify-draft|arxiv|...   build + audit
#   make figures / clean

PIPELINE := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

SRC            ?= DRAFT.md
ICML_SRC       ?= $(SRC)
BIB            ?= references.bib
FIG_DIR        ?= figures
OUT            ?= out
# Optional per-paper figure generator + its data deps (leave empty to skip).
FIGURES_SCRIPT ?=
RESULT_DEPS    ?=

PANDOC   := pandoc
TECTONIC := tectonic

NEURIPS_STY := neurips_2026.sty
ICLR_STY    := iclr2026_conference.sty
ICLR_BST    := iclr2026_conference.bst
ICLR_FANCY  := fancyhdr.sty
ICML_STY    := icml2026.sty
ICML_BST    := icml2026.bst

FILTERS       := --lua-filter $(PIPELINE)filters/figures.lua
# markdown-implicit_figures disabled so the Lua filter binds the
# "**Figure N.** ..." caption paragraph to the preceding image atomically.
PANDOC_COMMON := --from=markdown-implicit_figures $(FILTERS) --natbib --bibliography=$(BIB)

.PHONY: draft arxiv neurips neurips-final iclr iclr-final icml icml-final \
        figures clean lint-common lint-provenance lint-neurips lint-iclr lint-icml \
        audit verify-draft verify-arxiv verify-neurips verify-iclr verify-icml
.DEFAULT_GOAL := draft

$(NEURIPS_STY): $(PIPELINE)styles/neurips_2026.sty
	ln -sf $< $@
$(ICLR_STY): $(PIPELINE)styles/iclr2026_conference.sty
	ln -sf $< $@
$(ICLR_BST): $(PIPELINE)styles/iclr2026_conference.bst
	ln -sf $< $@
$(ICLR_FANCY): $(PIPELINE)styles/fancyhdr.sty
	ln -sf $< $@
$(ICML_STY): $(PIPELINE)styles/icml2026.sty
	ln -sf $< $@
$(ICML_BST): $(PIPELINE)styles/icml2026.bst
	ln -sf $< $@

$(OUT):
	mkdir -p $(OUT)

# ---------------------------------------------------------------------------
# Figures — regenerated before any PDF build when FIGURES_SCRIPT is set.
# figure-sizes.lua is always (re)generated; empty map when no figures exist.
# ---------------------------------------------------------------------------

FIGURE_STAMP := $(FIG_DIR)/.stamp

ifneq ($(strip $(FIGURES_SCRIPT)),)
$(FIGURE_STAMP): $(FIGURES_SCRIPT) $(RESULT_DEPS)
	python3 $(FIGURES_SCRIPT)
	@touch $@
else
$(FIGURE_STAMP):
	@mkdir -p $(FIG_DIR)
	@touch $@
endif

figures: $(FIGURE_STAMP)

build/figure-sizes.lua: $(FIGURE_STAMP) $(wildcard $(FIG_DIR)/*.pdf)
	@mkdir -p build
	@if ls $(FIG_DIR)/*.pdf >/dev/null 2>&1; then \
	  python3 $(PIPELINE)scripts/dump_figure_sizes.py $(FIG_DIR)/ > $@; \
	else echo 'return {}' > $@; fi

# ---------------------------------------------------------------------------
# draft — pretty private-review PDF
# ---------------------------------------------------------------------------

draft: $(OUT)/draft.pdf

$(OUT)/draft.pdf: $(SRC) $(BIB) $(PIPELINE)templates/draft.tex $(PIPELINE)filters/figures.lua build/figure-sizes.lua | $(OUT)
	$(PANDOC) $(SRC) \
	  --template=$(PIPELINE)templates/draft.tex \
	  $(PANDOC_COMMON) \
	  -o .draft.tex
	$(TECTONIC) --outdir=$(OUT) --chatter=minimal .draft.tex
	mv $(OUT)/.draft.pdf $(OUT)/draft.pdf
	mv .draft.tex $(OUT)/draft.tex

# ---------------------------------------------------------------------------
# arxiv — public preprint. Gated: no unverified markers may remain in SRC.
# ---------------------------------------------------------------------------

arxiv: lint-provenance $(OUT)/arxiv.pdf

$(OUT)/arxiv.pdf: $(SRC) $(BIB) $(PIPELINE)templates/draft.tex $(PIPELINE)filters/figures.lua build/figure-sizes.lua | $(OUT)
	$(PANDOC) $(SRC) \
	  --template=$(PIPELINE)templates/draft.tex \
	  $(PANDOC_COMMON) \
	  -o .arxiv.tex
	$(TECTONIC) --outdir=$(OUT) --chatter=minimal .arxiv.tex
	mv $(OUT)/.arxiv.pdf $(OUT)/arxiv.pdf
	mv .arxiv.tex $(OUT)/arxiv.tex

# Provenance gate: a public build may not contain draft-register markers.
#   †            = number quoted from registry, not re-derived at artifact
#   [?]          = citation whose ID was never verified at the source
#   TODO/XXX     = unfinished work
#   pre-gate     = the draft's own blocking-gates language
lint-provenance:
	@bad=$$(grep -nE '†|\[\?\]|TODO|XXX|pre-gate|NOT for distribution' $(SRC) || true); \
	if [ -n "$$bad" ]; then \
	  echo "FAIL lint-provenance: draft-register markers present in $(SRC):"; \
	  echo "$$bad" | head -20 | sed 's/^/    /'; \
	  echo "  re-derive/verify each item, then remove its marker."; \
	  exit 1; \
	fi; \
	echo "lint-provenance: clean"

# ---------------------------------------------------------------------------
# Venue submissions (anonymous; -final adds author info)
# ---------------------------------------------------------------------------

neurips: $(OUT)/neurips.pdf

$(OUT)/neurips.pdf: $(SRC) $(BIB) $(PIPELINE)templates/neurips.tex $(NEURIPS_STY) $(PIPELINE)filters/figures.lua build/figure-sizes.lua | $(OUT)
	$(PANDOC) $(SRC) \
	  --template=$(PIPELINE)templates/neurips.tex \
	  $(PANDOC_COMMON) \
	  -o .neurips.tex
	$(TECTONIC) --outdir=$(OUT) --chatter=minimal .neurips.tex
	mv $(OUT)/.neurips.pdf $(OUT)/neurips.pdf
	mv .neurips.tex $(OUT)/neurips.tex

neurips-final: override PANDOC_COMMON += --metadata final=true
neurips-final: lint-provenance $(OUT)/neurips.pdf

iclr: $(OUT)/iclr.pdf

$(OUT)/iclr.pdf: $(SRC) $(BIB) $(PIPELINE)templates/iclr.tex $(ICLR_STY) $(ICLR_BST) $(ICLR_FANCY) $(PIPELINE)filters/figures.lua build/figure-sizes.lua | $(OUT)
	$(PANDOC) $(SRC) \
	  --template=$(PIPELINE)templates/iclr.tex \
	  $(PANDOC_COMMON) \
	  -o .iclr.tex
	$(TECTONIC) --outdir=$(OUT) --chatter=minimal .iclr.tex
	mv $(OUT)/.iclr.pdf $(OUT)/iclr.pdf
	mv .iclr.tex $(OUT)/iclr.tex

iclr-final: override PANDOC_COMMON += --metadata final=true
iclr-final: lint-provenance $(OUT)/iclr.pdf

icml: $(OUT)/icml.pdf

$(OUT)/icml.pdf: $(ICML_SRC) $(BIB) $(PIPELINE)templates/icml.tex $(ICML_STY) $(ICML_BST) $(PIPELINE)filters/figures.lua build/figure-sizes.lua | $(OUT)
	$(PANDOC) $(ICML_SRC) \
	  --template=$(PIPELINE)templates/icml.tex \
	  --shift-heading-level-by=-1 \
	  $(PANDOC_COMMON) \
	  -o .icml.tex
	python3 $(PIPELINE)scripts/longtable_to_tabular.py .icml.tex
	$(TECTONIC) --outdir=$(OUT) --chatter=minimal .icml.tex
	mv $(OUT)/.icml.pdf $(OUT)/icml.pdf
	mv .icml.tex $(OUT)/icml.tex

icml-final: override PANDOC_COMMON += --metadata final=true
icml-final: lint-provenance $(OUT)/icml.pdf

# ---------------------------------------------------------------------------
# Lints — page counts, anonymization, citations resolve, figures exist.
# ---------------------------------------------------------------------------

ANON_PATTERN ?= \b(abay|bektursun)\b

lint-neurips: $(OUT)/neurips.pdf lint-common
	@pages=$$(pdfinfo $(OUT)/neurips.pdf | awk '/^Pages:/ {print $$2}'); \
	  echo "NeurIPS PDF: $$pages total pages (main body limit = 9)"; \
	  [ $$pages -le 9 ] || echo "  WARN: exceeds 9 pages"
	@! grep -iE '$(ANON_PATTERN)' $(OUT)/neurips.tex || { echo "FAIL: author name leaked"; exit 1; }
	@echo "anonymization check: passed"

lint-iclr: $(OUT)/iclr.pdf lint-common
	@pages=$$(pdfinfo $(OUT)/iclr.pdf | awk '/^Pages:/ {print $$2}'); \
	  echo "ICLR PDF: $$pages total pages (main body limit = 10)"; \
	  [ $$pages -le 10 ] || echo "  WARN: exceeds 10 pages"
	@! grep -iE '$(ANON_PATTERN)' $(OUT)/iclr.tex || { echo "FAIL: author name leaked"; exit 1; }
	@echo "anonymization check: passed"

lint-icml: $(OUT)/icml.pdf lint-common
	@pages=$$(pdfinfo $(OUT)/icml.pdf | awk '/^Pages:/ {print $$2}'); \
	  echo "ICML PDF: $$pages total pages (main body limit = 8)"; \
	  [ $$pages -le 8 ] || echo "  WARN: exceeds 8 pages"
	@! grep -iE '$(ANON_PATTERN)' $(OUT)/icml.tex || { echo "FAIL: author name leaked"; exit 1; }
	@echo "anonymization check: passed"

lint-common:
	@for t in $(OUT)/neurips.tex $(OUT)/iclr.tex $(OUT)/icml.tex $(OUT)/arxiv.tex $(OUT)/draft.tex; do \
	  [ -f $$t ] || continue; \
	  echo "--- $$t"; \
	  missing=$$(grep -oE '$(FIG_DIR)/[A-Za-z0-9_.-]+' $$t | sort -u | while read p; do [ -f $$p ] || echo $$p; done); \
	  if [ -n "$$missing" ]; then echo "  MISSING FIGURES:"; echo "$$missing" | sed 's/^/    /'; exit 1; fi; \
	  undef=$$(grep -Eo '\\cite[tp]?\{[^}]+\}' $$t | sed -E 's/\\cite[tp]?\{//; s/\}//' | tr ',' '\n' | sort -u | while read k; do grep -q "@[^{]*{$$k," $(BIB) || echo $$k; done); \
	  if [ -n "$$undef" ]; then echo "  UNDEFINED CITATIONS:"; echo "$$undef" | sed 's/^/    /'; exit 1; fi; \
	  echo "  figures: all present, citations: all resolved"; \
	done

# ---------------------------------------------------------------------------
# audit — render pages at 75dpi and flag layout defects (see audit_pages.py)
# ---------------------------------------------------------------------------

T ?= draft

audit: $(OUT)/$(T).pdf
	@rm -rf $(OUT)/audit_$(T)
	@mkdir -p $(OUT)/audit_$(T)
	@pdftoppm -r 75 $< $(OUT)/audit_$(T)/p -png
	@python3 $(PIPELINE)scripts/audit_pages.py $(OUT)/audit_$(T) $(T)

verify-draft:   ; @$(MAKE) draft   && $(MAKE) audit T=draft
verify-arxiv:   ; @$(MAKE) arxiv   && $(MAKE) audit T=arxiv
verify-neurips: ; @$(MAKE) neurips && $(MAKE) audit T=neurips
verify-iclr:    ; @$(MAKE) iclr    && $(MAKE) audit T=iclr
verify-icml:    ; @$(MAKE) icml    && $(MAKE) audit T=icml

clean:
	rm -rf $(OUT) build
	rm -f $(FIGURE_STAMP) $(NEURIPS_STY) $(ICLR_STY) $(ICLR_BST) $(ICLR_FANCY) $(ICML_STY) $(ICML_BST)
