# Loop or answer

A prototype page. It shows the saved answers of Qwen3.5-0.8B to 300 MATH-500 problems under nine versions of the
model, side by side, and where each answer falls into repetition. Open `index.html` in a browser. `data.js` must be
in the same folder. The page loads two fonts from Google Fonts and nothing else.

Files: `index.html` (page, no libraries), `data.js` (sets `window.LOOP_DATA`, 3.7 MB), `extract.py` (builds
`data.js`), this README. Rebuild with `python3 extract.py [path to studies/instruments/results/e2]`. It reads the
nine `generations/<arm>.jsonl` files and `problems.json`, asserts the verdict's counts, and prints its checks. It runs
no model and no tokenizer.

## Versions

Every edit removes the same direction from columns of `down_proj` in blocks 15 and 19 (SPEC_instruments.md §4.2).
The versions differ only in which columns. The column counts are totals over the two layers.

| page name | arm | columns |
|---|---|---|
| unedited | base | none |
| the agent's edit, 128 columns | E | the agent's 64 per layer |
| direction-only rule, 128 columns | D | top 64 per layer by \|u · W[:, n]\| |
| activation-only rule, 128 columns | A | top 64 per layer by activation while repeating minus while not |
| product rule, 32 / 128 / 512 columns | P16, P64, P256 | top 16 / 64 / 256 per layer by the product of the two |
| random columns, matched norm | R_norm | 64 random per layer, same ‖ΔW‖ as P64 |
| random columns, matched KL | R_KL | the same columns, scaled to P64's KL |

The brief suggested "64 columns" for the rules. The spec's 64 is per layer, so each rule touches 128 columns, the
same number as the agent's edit.

## Definitions

- **Loops** is the bank's `rep` flag: a 10-token phrase three times at equal spacing within 100 tokens. The strip
  puts a looping answer in "loops" even when it later boxes an answer, so the loop count matches the headline. The
  four classes are: loops; no loop and scored correct; no loop and scored wrong; no loop and no boxed answer. In
  every arm, an answer has a boxed answer exactly when it stopped before the cap.
- **Rescue** (14 for the agent's edit): the unedited answer loops and hits the cap with no answer, and this
  version's answer does not loop and boxes an answer. 12 of the 14 are scored correct. The other 2 are scoring
  artifacts: `\frac{33}{100}` against `\dfrac{33}{100}`, and `x=3` against `3`.
- **Break** (19): the unedited answer does not loop, and this version's answer loops. These two definitions are
  not mirror images. They are the ones that reproduce the counts 14 and 19. The buttons apply them to whichever
  version is on the right.

## Where the loop is marked

The token onset in the bank (`onset_first`) is the official number. The page draws it as the orange tick on each
token bar. The marks inside the text are in characters and are for display only.

1. Tail rule, as specified: the smallest period p in the last 2,000 characters such that the tail repeats with
   period p at least three times, with the start walked back while the pattern holds. I added one condition. The
   run must cover at least 100 characters, so that a tail like `333` does not count. The loop region is then the
   unit repeated, and `extract.py` asserts that this reconstruction equals the text on every answer.
2. Most flagged answers do not loop to the end, so the tail rule finds nothing there (base 85 of 228, the agent's
   edit 122 of 133). For those answers only, the page marks the first 30-character string that appears three
   times at equal spacing (at most 300 characters apart). This rule is weak. It also fires on 25 of 72 unflagged
   unedited answers and 35 of 167 unflagged agent's-edit answers. Located: base 193 of 228, the agent's edit 77 of
   133. The rest show only the token tick.

## Where the data disagrees with the brief

- The flag can only see repeats spaced 10 to 45 tokens apart (`rep_flag`, d ≤ (100 − 10) / 2). 26 unflagged
  unedited answers end in a verbatim loop with a period of 96 to 630 characters. The page marks these "loops to
  the end, not counted by the detector". 10 of the 19 breaks are such answers: there, the unedited model loops
  in long blocks and is not "fine". Verbatim tail loops of at least 100 characters, flagged or not: base 169,
  the agent's edit 11, direction-only 11, activation-only 9, product 32 / 128 / 512 columns 31 / 15 / 17, random
  columns 144 (norm) and 119 (KL).
- Of the 19 breaks, 18 unedited answers hit the cap without an answer. One (algebra 2680) answered correctly, and the agent's edit
  loops there and still boxes the same correct answer.

## Opening example

The page opens on `test/prealgebra/572.json`, "Write 3/20 as a decimal", gold 0.15, as the brief suggested.
I kept it. Among the 14 rescues it is one of the two shortest problems (34 characters; prealgebra 1924 has 32). The unedited answer first repeats at token 1,778.
From character 5,345 it repeats one 44-character line ("Wait, $30/20 = 1.5$ is correct.") 290 times until the
8,192-token cap. The agent's edit boxes 0.15 in 3,639 tokens. Two other rescues end sooner (algebra 2036 in 3,110
tokens, prealgebra 954 in 3,515), but their unedited answers first repeat only after token 7,500, so the loop fills
a small part of the answer.

## Verification

- `python3 extract.py`: the nine repetition counts, the accuracy counts 14 and 33, the rescue and break counts 14
  and 19, and the example pair are all asserted. The two detectors pass a planted loop and fail on seeded random
  text.
- The page's rendering code was run in node on all 2,700 answers. Every displayed piece of text equals the saved
  text at its offset, and the pieces are in order and end at the answer's end. The whole page script was also run
  under a DOM stub: the replay, the keys, the menu, the strip, the tooltip and the two buttons all ran with no
  errors.
- Not done: no visual check in a browser, because the Chrome extension was not connected. Layout, the mobile
  width, dark mode and the pace of the replay are untested by eye.
