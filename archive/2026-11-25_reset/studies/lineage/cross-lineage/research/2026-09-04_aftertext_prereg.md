# Pre-registration — the `--after-text` contrast (row 2)

**Written 2026-09-04 09:10 CDT, BEFORE the run exists.** The launch is queued and capacity-blocked; no
`after-text` or `before-shell-text` number has been produced anywhere, at any scale, on any row. Recorded
now precisely because this is the experiment whose result I most want to come out a particular way, and
that is the condition under which a prediction is worth the least and a pre-registration is worth the
most.

Frozen at commit: see `git log -1` at the time of this file's commit. Instrument:
`infra/aws_pg/jobs/matrix_behaviour.py --after-text`, added 2026-09-04, additivity verified by
byte-identical flag-off dry-run.

## The question

Wave 1 (`2026-09-04_mendeleev_wave1_result.md` §2.2) found damage and instrument-invalidity perfectly
confounded: every row with S lost ≥ 0.48 fails a gate, every row passing all gates has S lost ≤ 0.072. (`2026-09-04_mendeleev_wave1_result.md` §1)
Two readings survive that evidence, and they are not distinguishable by anything banked:

- **H_real** — PaliGemma installs genuinely destroy the letter readout. The gates fail for a *separate*
  reason (the shell's own cost, the surface split), and the damage is real underneath.
- **H_shell** — the damage IS the measurement. Read both members through one forward and it shrinks
  toward the benign band.

`before-shell-text → after-text` puts both members through the same text forward with no image on either
side, so `S_shell`/`K_shell` have nothing to void.

## Predictions, with the observation that would embarrass each

| # | quantity | prediction | P | what would embarrass it |
|---|---|---|---|---|
| 1 | S lost, `before-shell-text → after-text`, confirmation | **≥ 0.45** (H_real: most of the loss survives) | 0.55 | ≤ 0.20, i.e. it collapses into the benign band | PREDICTION |
| 2 | K lost, same contrast | ≤ 0.30 | 0.60 | K lost ≥ S lost (then nothing is skill-specific) | PREDICTION |
| 3 | `gates.text_parity` (frozen `k_shell_parity`) | **VALID** on ≥ 1 half | 0.65 | VOID on both — the new arm is no cleaner than the old | PREDICTION |
| 4 | `text_encoder_parity.bos_present` | true for both members | 0.60 | false → BOS-less Gemma read, the ERLANGEN c6b void; every number VOID | PREDICTION |
| 5 | `ppl_text_forward` on `after-text` | ratio < 20 vs `before-shell-text` | 0.55 | ≥ 20 → the pixel-free VLM forward is broken, not measuring | PREDICTION |
| 6 | validity pair `before-text → before-shell-text` | large ppl gap persists (the 18558.6 vs 7.966 wrapper effect) | 0.75 | it vanishes → the wrapper cost was an artifact of the image path, not the shell | PREDICTION |

**Composite call, stated plainly so it can be wrong (PREDICTION):** I expect **H_real** — prediction 1 lands ≥ 0.45 and
the letter loss substantially survives removal of the shell. My stated reason is that the 2-10B off-shell
recompute already showed S lost 0.714 against the text baseline versus 0.707 banked, i.e. the shell (`2026-09-03_shell_confound_recompute.md` §1)
accounted for almost none of the letter loss on that row. My stated reason to distrust myself is that
this is the outcome that rescues the program's headline, and I have wanted it all night.

## Frozen decision rule (no threshold invented after the fact)

- If **1 ≥ 0.45 and 3 is VALID**: §2.2's confound is broken. PaliGemma damage is real and measurable, and (PREDICTION)
  wave 1's void becomes an instrument problem we solved rather than a confound we could not separate.
- If **1 ≤ 0.20**: H_shell. The wave-1 headline is retracted, not softened — the effect was the shell, (PREDICTION)
  and every PaliGemma number in this program is re-scoped to "not measured".
- If **0.20 < 1 < 0.45**: INDETERMINATE. Reported as such, with both readings, and no verdict claimed. (PREDICTION)
- If **3 is VOID on both halves, or 4 fails, or 5 fails**: the new arm is VOID and answers nothing. It
  does NOT become weak evidence for whichever side I prefer. This is the branch I am most likely to
  rationalise around, which is why it is written down first.

## Scope

One row (2), one contrast, `--cols S,K,ppl`, both halves, n = 285 per half. A result here does not (roster: `mendeleev_roster.json`)
generalise to 1a, 2-10B or 3b; each would need its own run. Row 2's own §12.10 preflight is still
FAILING on cloze-healthy (stale-reference hypothesis unresolved), so **K numbers from this run inherit
that caveat** and prediction 2 is scored as provisional regardless of where it lands.

---

# UNBLINDING — 2026-09-04 10:10. The arm is VOID. It answers nothing.

Run: `results/mdl/S2/2_beh_aftertext/op1`, `STATUS exit=0`, all five members banked
(`before-text`, `before`, `before-shell-text`, `after`, `after-text`).

**I have not read the S or K accuracies from this run, and will not until the instrument is repaired.**
The frozen rule above says a VOID arm answers nothing and does not become weak evidence for the side I
prefer. All three of its gates VOID.

| gate | value | verdict |
|---|---|---|
| `text_encoder_parity` | `bos_present`: before-text **true**, before-shell-text **false**, after-text **false** | **VOID-text-encoder** |
| `ppl_text_forward` | before-text 8.4287 vs before-shell-text **15507.58**, factor 1839.85 against a bar of 20 | **VOID-ppl-forward** |
| `text_parity` (frozen `k_shell_parity`) | S_shell and K_shell VOID on **both** halves | **VOID-shell** |

## Predictions scored, whichever way they landed

| # | predicted | P | observed | result |
|---|---|---|---|---|
| 3 | `text_parity` VALID on ≥ 1 half | 0.65 | VOID on both | **MISS** |
| 4 | `bos_present` true for both members | 0.60 | false on both shell arms | **MISS** |
| 5 | `ppl_text_forward` ratio < 20 | 0.55 | 1839.85 | **MISS, badly** |
| 6 | the wrapper ppl gap persists | 0.75 | 8.43 → 15507.58 | **HIT** |
| 1, 2 | S / K lost off-shell | — | **not read** | **unscored — the arm is VOID** |

Four of five scoreable predictions missed. The one that hit is the one that predicted the *problem*.

## The cause, which is specific and fixable

`bos_present: false` on both shell-derived text arms is the whole story. `PaliGemmaProcessor` inserts
BOS itself; reading through its bare tokenizer drops it, so `before-shell-text` and `after-text` were
scored on a Gemma model **with no start token** — the ERLANGEN c6b defect, which this repo already
knows about and already fixes elsewhere (`text_eval.clean_text_perplexity` gained BOS prefixing for
exactly this reason). The fix was not applied on this path. The perplexity of 15507.58 against 8.43 is
that missing token, not a property of the model, and it is why `text_parity` voids too: the two arms
were not asked the same question.

**The gates did their job.** They were built today with the explicit requirement that they be able to
fail, and on their first real run they failed correctly and stopped a garbage number from being read.
That is the opposite of tonight's dominant defect class, and worth recording as such.

**Standing.** The wave-1 §2.2 confound — damage and instrument-invalidity perfectly correlated — is
**still unresolved**. This run did not test it. Next step: prepend BOS on the shell-derived text arms,
re-run, and score against these same frozen predictions, which stay as written.
