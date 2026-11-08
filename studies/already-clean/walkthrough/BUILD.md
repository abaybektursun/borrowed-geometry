# Build contract for the public walkthrough, second edition

Written 2026-11-08 by the head. Every builder, writer and checker follows this file. The plan is
`PLAN_PUBLIC_2026-11-08.md` (chapters, mechanisms, pictures, vocabulary). The first edition's conventions are in
`VISUALS_PLAN.md` and in the seven existing picture folders; this edition keeps them and adds the contracts below.

## 1. Layout

```
studies/already-clean/walkthrough/
  index.html            the article: eleven chapters, pictures mounted inline, one reading column
  site.css              the one stylesheet (tokens, type, layout, picture frame, caption, controls)
  site.js               shared helpers: mount registry, number formatting, hover value box, theme
  notebook/index.html   the first edition's chronology, moved verbatim, dated
  <picture>/            one folder per picture (existing seven; new m01 ... m12, f08 ... f13)
    extract.py          reads the banked files, writes data.js; prints each input's sha256
    data.js             window.<ID>_DATA = {...}; includes meta.sources = [{path, sha256}], meta.commit
    <picture>.js        builds the picture inside the element with id "<picture>"; reads window.<ID>_DATA
    index.html          the standalone page: site.css, the caption, the data link, the same mount
  tools/
    scan_vocab.py       fails on any word from the plan's §2 left column in html/js text
    check_numbers.py    lists every number in index.html captions and finds it in a data.js or a named file
    build_pages.sh      copies the site to a clean gh-pages tree (no .py, no .md, no plans)
```

Existing pages keep their folder names and ids. Each existing page is retrofitted to `site.css` by replacing its own
tokens block with a link to `site.css`; its layout rules stay in its own css file only where they are specific to it.

## 2. The picture contract

- One picture, one folder, one `extract.py`, one `data.js`, one script, one standalone page.
- `extract.py` takes no network and no GPU. It reads only files in this repository (or a file the plan names on S3,
  fetched once by the head and committed). It writes `data.js` and prints `path sha256` for every input. The same
  shas go into `data.js` under `meta.sources`, with `meta.commit` = the source tree's commit.
- The script builds into `document.getElementById('<picture>')`. It throws if `data.js` is missing. It uses no
  framework and no network. It reads nothing but its data object and the shared helpers.
- Interaction: hover or tap shows the exact value and the item's name; a drag moves through snapshots where there is
  a time axis; one toggle switches one condition where the plan names one. Nothing animates on its own.
- Every number drawn is a datum from `data.js`. Nothing is illustrative.
- The caption is one sentence that states what the picture shows (the sentence from the plan's §4), then a "data"
  link to the source file's path at `meta.commit` in the public repository.
- Phone first: the picture is legible at 360 px wide; controls are at least 40 px tall; text is at least 14 px.
- Colours come from `site.css` tokens only: `--ink` for the thing measured, `--accent` for the claim or the carrier,
  `--control` for the control or the baseline, `--muted` for everything else. The same meaning keeps the same colour
  on every page.
- Light and dark both work; the existing pages' token names are kept.

## 3. The article contract

- One reading column, 68 characters wide for prose; a picture may widen to 960 px.
- Eleven chapters in the order of the plan's §3, each with the same five parts under one `h2`: the question, what we
  did, the picture with its caption, what we decided and why, the question it opened. The part names are not shown
  as headings; the prose carries them.
- Mechanism pictures (M1 to M12) sit in a chapter 0, "What the operations are", and are linked from the first use
  of each term. A reader who knows the operation can skip chapter 0.
- A number appears in prose only when it is also in a picture or a table on the page.
- Every date is written once per chapter as "24 October".
- Internal words never appear (plan §2). `tools/scan_vocab.py` runs before every publish and fails the build.
- Each chapter's "we decided because" sentence has a `data-journal` attribute naming the dated journal entry it
  rests on, so the checker can find it.

## 4. Provenance and checks

- `tools/check_numbers.py` extracts every number from captions and prose and finds it in a `data.js` or in a file
  named by a `data-source` attribute; a number found nowhere fails the build.
- The fresh reader's check (plan §5 step 4) is run on the built site, not on the source: every number against its
  file, every caption against its data, every decision against its journal entry, the vocabulary scan, and a read at
  phone width.
- The gh-pages tree holds only what the browser needs: html, css, js, data.js, images. No python, no markdown, no
  plans, no audits.

## 5. Order of work

1. `site.css`, `site.js`, the retrofit of one existing page as the example, and `tools/` (one worker).
2. `extract.py` and `data.js` for every new picture, from the files the plan names (one worker; fetch from S3 only
   what the plan names, once).
3. The new pictures, two workers at a time, each in its own worktree, each one folder.
4. The retrofit of the remaining existing pages to `site.css`.
5. The prose (the head), then `index.html` assembled with the mounts.
6. The checks, then the publish to `gh-pages` of both repositories.

Each worker commits named files on its own branch and reports the commit; the head merges. One writer per file.
