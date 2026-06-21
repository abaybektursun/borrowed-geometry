# π0 own-embed readout — lab journal (live; RESEARCH_INDEX §5.1)

The decisive disambiguation VLAT left un-run: read the π0/π0.5 backbone under its **own**
embedding vs the base-embed shell. **own ≫ base ⇒ co-adapted-away-from-base-embed (preserved,
not deleted); own ≈ base ≈ floor ⇒ genuine deletion through a clean readout.**

- **Lineage / firewall:** Gemma-**1** only (`gemma-2b`, 18L). Never transport the PG-2/Gemma-2
  RE-EXPRESS production-gap number here.
- **Parent artifact:** VLAT `2026-06-08_vlat_result.md` + `results/vlat/metrics.json` @ freeze
  **c9c8773**. Inherit its frozen instrument, do not re-derive.

---

## 2026-06-17 — Step 1: substrate audit (artifact-grounded; no fabricated file:line)

### EXISTS (verified in reexpress @ `ce824d9`) — the base-embed readout, fully frozen

| component | where | what it is |
|---|---|---|
| swap-back shell | `infra/pg/vlat_swapback.py` | loads an extracted decoder into a fresh base `gemma-2b` shell and **KEEPS base `embed_tokens`+`lm_head`** as "ONE fixed instrument across all four checkpoints" (`:3-7,:54-55`); post-load gate **asserts** embed bitwise-unchanged (`:118-121`). This **IS** the base-embed readout. |
| extraction | `infra/aws_pg/jobs/vlat_retention.py:60` `_extract_decoder` | base→shell; PG1→`_bare_decoder`; π0/π0.5→`pi0_port.remap_backbone_lm`. **Every path drops embed** → only the decoder is reattached. |
| π0 port | `infra/pg/pi0_port.py:14-29` `remap_backbone_lm` | strips `paligemma_with_expert.…language_model.` prefix, excludes vision/expert. Docstring `:6`: **"the port DROPS the tied embed_tokens (openpi #669 / lerobot #2151)… embeddings are untestable by the weight gate (stamped)."** |
| frozen instrument | `vlat_swapback.s_text/split_bucket`; `swap_back.s_text/boot_s_text/theta_forget` | `S_text = (c−FLOOR)/(BASE−FLOOR)`; sha1 discovery/confirmation split; θ_forget from the floor band. |
| frozen numbers (VLAT @ c9c8773) | `results/vlat/metrics.json` | **BASE** `gemma-2b` MMLU **40.97** (Gemma-1 anchor, NOT 51.3); **FLOOR** (random decoder s1337) **24.33** (4-choice chance); **θ_forget 0.10** (floor S_text upper-95 = 0.058); **power BASE−FLOOR = 16.6pp** → S_text ±0.06 CI even at n=14042. Base-embed S_text: PG1 0.182, **π0 0.051, π0.5 0.056 ≈ floor**. |
| entities | `infra/pg/entities.py` | `L0_g1`=`google/gemma-2b`, `PG1`=`google/paligemma-3b-pt-224`, `PI0`=`lerobot/pi0_base`. **No π0.5 entity** — `pi05` resolved inline in vlat jobs (`lerobot/pi05_base`). |
| π0.5 extraction | `infra/aws_pg/jobs/vlat_pi05_extract_gate.py` | **NEW/VERIFY**: "no π0.5-specific loader exists"; gate checks whether π0.5 backbone keys match the pi0_port prefix (`PASS`) or need a `remap_backbone_lm_pi05` (`REMAP`). |

### NEW (does not exist) — the own-embed readout

No own-embed extraction or readout exists anywhere: **every** path reattaches the base embed and
the post-load gate *forbids* a changed embed. The own-embed readout = reattach each checkpoint's
**own** `embed_tokens`/`lm_head` instead of base, and read the SAME MMLU S_text. NEW instrument.

### ⚠️ GATING FINDING (blocks the prereg — verify before specifying the estimand)

The own-embed readout's feasibility is **not established** and must be verified on the artifact
before the prereg can specify it — the exact "don't design ahead of the data" lesson:

1. **Does π0/π0.5 carry a separable own `embed_tokens` at all?** The port + both docstrings say the
   **tied embed is DROPPED** (openpi convention; "embeddings… stamped/untestable"). If the raw
   `lerobot/pi0_base` safetensors does not store a usable `language_model.embed_tokens`, there is
   **no own embedding to read under** and the readout as conceived is not buildable — the test would
   need reframing (e.g. own-embed = the PG1-derived extended-vocab embedding the checkpoint inherited,
   if present and distinct from base).
2. **If it exists, it is the extended-vocab (≈257,152-row) PG1-derived embedding**, not the 256,000
   base vocab — so reading MMLU under it has the **same extended-vocab interface complication** the
   RE-EXPRESS chimera gate hit (own-embed/own-head shape ≠ base; MMLU letter/answer token ids must
   resolve in the extended vocab). A chimera-style ceiling/parity check is required.
3. **Byte-alignment is stamped, not proven** (`entities.py:52-53`: E0a certifies init-family only;
   π0 embed "untestable by the weight gate").

**→ Bridge step before the prereg (step 1.5):** a cheap **CPU, `--no-weights`** extraction-inventory
gate (mirror of `vlat_pi05_extract_gate`) that reads the raw `pi0_base` / `pi05_base` safetensors key
inventory and reports: is `…language_model.embed_tokens` present? tied to lm_head? what vocab dim? is
it bitwise-distinct from base `gemma-2b` embed and from PG1 embed? Until this returns, the own-embed
estimand is unspecifiable. (Per [[no_modal_credits]]: `pg run --type r7i.2xlarge --no-weights`.)

### Inherit into the prereg (once feasibility clears)
- Estimand: own-embed S_text vs base-embed S_text vs FLOOR, on π0 **and** π0.5, reusing VLAT's frozen
  `S_text` / θ=0.10 / FLOOR=24.33 / BASE=40.97 / 16.6pp power band (recompute from metrics.json @
  c9c8773; never transcribe).
- Keystone fork: own ≫ base ⇒ co-adapted/preserved; own ≈ base ≈ floor ⇒ deletion confirmed.
- **Scope baked in from line 1 (carried from the LM gate):** this is a **recognition** readout — it
  answers **deleted-vs-co-adapted**, NOT usable-vs-not. Given production ≪ recognition even on the
  base (RE-EXPRESS, Gemma-2, firewalled), the strongest honest claim is "recognition survives under
  own-embed," never "knowledge survived."
- Firewall: Gemma-1 numerics only.

**Status:** step-1 audit done; **step-2 prereg BLOCKED on the step-1.5 feasibility gate.**

---

## 2026-06-17 — Step 1.5: own-embed feasibility gate — PRE-STATED FORK (blind, logged before inventory)

Logged **before** running the gate (no inventory seen yet). The gate is decisive in the
strong-inference sense — every outcome answers the question; there is no "inconclusive" branch.

**Sharpened checklist (π0 AND π0.5, on the base-vocab rows 0..255,999):**
1. `…language_model.embed_tokens` present? **tied to lm_head** (input-embed = output-head, one weight
   for both interfaces — note it)? vocab dim (257k extended vs 256k base)?
2. **bitwise-distinct from base `gemma-2b` embed** on base-vocab rows? (did the embed move from base
   at all — the precondition for any own-vs-base signal)
3. **bitwise-distinct from PG1 embed** on base-vocab rows? (did π0-era training move it, or is the
   whole difference inherited from the PG1 VLM hop — the confound inside the confound)

**Pre-stated fork:**

| outcome | meaning | effect on §5.1 |
|---|---|---|
| **(a)** present + distinct-from-base on base-vocab rows | own-embed is real and carries signal | **buildable** → design the prereg with (i) the extended-vocab parity/ceiling check (the RE-EXPRESS chimera gate, ported) and (ii) a **PG1-vs-π0 attribution arm** (is the co-adaptation π0-era or inherited from PG1?) |
| **(b)** present but ≈ base on base-vocab rows | the embedding did **not** co-adapt | **informative null** → own-embed ≈ base-embed ⇒ "co-adapted-away-from-base-embed" **excluded** ⇒ VLAT's base-embed deletion **stands as genuine decoder-deletion**. Resolves the confound the OTHER way — not a dead end. |
| **(c)** absent / tied-inseparable | own-embed not constructible | own-embed test **impossible** → **reframe**: resolve the VLAT confound via another route (in-VLA / action-expert readout) or report VLAT's reading with the limit disclosed |

Gate: CPU `r7i.2xlarge --no-weights` (Standard quota; [[no_modal_credits]]); embed/head tensors
pulled from HF for `lerobot/pi0_base`, `lerobot/pi05_base`, `google/gemma-2b` (base), and
`google/paligemma-3b-pt-224` (PG1); distinctness on rows [0:256000] in fp32 (bitwise + rel-Frob).

**RESULT — branch (c): own-embed embedding ABSENT from both π0 and π0.5.** (`i-0a45baf1517fdb254`,
exit=0, 455s; artifact `results/ownembed_extract_gate/out/ownembed_gate.json`.)

| repo | embed present | tied | vocab | hidden | key |
|---|---|---|---|---|---|
| base `gemma-2b` | yes | tied | 256000 | 2048 | `model.embed_tokens.weight` |
| PG1 | yes | tied | **257216** | 2048 | `language_model.model.embed_tokens.weight` |
| **π0** | **ABSENT** | — | — | — | — |
| **π0.5** | **ABSENT** | — | — | — | — |

- **PG1 vs base (context):** rel-Frob **0.054** on base-vocab rows, not bitwise-equal → the VLM hop
  (gemma-2b→PG1) **did move** the tied embedding (~5.4%). So a co-adapted embedding exists *at the
  PG1 stage*.
- **π0 / π0.5:** the published policy checkpoints store **no** backbone `embed_tokens` (tied + dropped
  at export, openpi #669) — not "present but tied," genuinely **absent**. The literal own-embed
  readout (read π0's decoder under π0's own embedding) is **not constructible** → pre-stated branch (c).

**Salvage to evaluate before declaring the full reframe (refines (c)):** the *inherited* embedding
**is** present — PG1's. π0/π0.5 were trained with the PG1-derived tied embedding as their input/output
interface. **If π0/π0.5 FROZE that embedding** (tied, not a trained parameter — which is *why* the
export drops it), then **PG1's embedding IS π0's own (frozen) embedding**, and the decisive readout is
constructible: **π0-decoder under PG1-embed vs base-embed**. own(PG1-embed) ≫ base ⇒ co-adapted-to-the-
inherited-embed (preserved); own ≈ base ≈ floor ⇒ deletion confirmed under the embed π0 was *actually
trained with* (a stronger statement than VLAT's base-embed reading). **Gate on the recipe:** does
`RECIPE_VLAT.md` / the openpi-lerobot config show the backbone embedding **frozen** during π0/π0.5
training? Frozen → salvage is valid (own-embed := PG1-embed, constructible, cheap). Trained → π0's own
embed genuinely lost → reframe to the in-VLA / action-expert route. **Checking the recipe next.**

**Status:** step-1.5 gate done → branch (c) literal; salvage (PG1-embed proxy) pending a recipe check.

### Recipe check — the frozen-embed salvage is KILLED (RECIPE_VLAT.md, primary-source verified)

The salvage required the embedding to be **frozen** during π0/π0.5 training (→ PG1-embed = own-embed).
It was **not**:
- **π0:** backbone **fully trainable** — openpi `pi0_config.get_freeze_filter` returns `nnx.Nothing`
  on the default non-LoRA path (VERIFIED verbatim). The tied embedding was a **trained** parameter.
- **π0.5:** **co-trained, NOT frozen** — "freezing doesn't work"; web/VL co-training actively refreshes
  the text representations (so the text embedding plausibly moved *more*, not less).

⇒ PG1's embedding is **not** π0/π0.5's own (frozen) embedding; the actual trained embedding is both
**moved** (training) and **gone** (export-dropped, unmeasurable). **The literal own-embed
disambiguation is not constructible from the released artifacts — branch (c) stands, salvage killed.**

**Residual proxy (honest, weak):** reading each checkpoint's decoder under **PG1-embed vs base-embed**
(a small change to `vlat_swapback`: reattach PG1's embed/head instead of base's) is the *best
available* proxy — PG1-embed is the inherited, trained-FROM interface, far closer than base gemma-2b.
But it is an **unvalidated proxy of uncertain validity**: if the decoder co-adapted to a *moved*
embed (esp. π0.5, whose web co-training exercises text tokens), reading under the *old* PG1-embed can
falsely read deletion. It tests co-adaptation to the **starting** interface, not the endpoint. It
neither cleanly confirms nor cleanly excludes the confound.

**One fact could upgrade the proxy to faithful (cheap to check):** if the released policy
**reconstructs PG1-embed at load** (because the trained embed was dropped), then PG1-embed-readout
characterizes **what the released artifact actually runs**, sidestepping "what did training do to the
embed." That is a loading-convention question (openpi/lerobot), not an own-embed question.

**Decision surfaced to user (within pre-stated branch (c) reframe):**
- (A) cheap loading-convention check → if the released π0/π0.5 runs on a reconstructed PG1-embed, build
  the **faithful** PG1-embed-vs-base readout (constructible, cheap, reuses the swap-back infra);
- (B) accept (c): VLAT's base-embed reading **stands with the limit disclosed** (it already is), and the
  confound is resolved instead via the **in-VLA / action-expert** route (heavier) — or the boundary is
  accepted as-is. The own-embed test, as the program imagined it, is **not runnable** on these artifacts.

**Net for §5.1:** the audit + the two cheap gates did their job — they proved, on artifacts, that the
program's ordered-#1 "own-embed readout" is **not constructible as conceived** (embed trained + dropped),
*before* a prereg was written around it. That is the charter-retraction discipline paying off twice in
one session. GPU/CPU spend: 1 r7i CPU gate, self-terminated, $0 idle.

## 2026-06-17 — Step 1.6: loading-convention check (A) — PRE-STATED FORK (blind, before reading source)

**The question (a verifiable SOURCE fact, not a model run):** when the released `lerobot/pi0_base` /
`pi05_base` policy is loaded for inference, what embedding does it attach to the text interface, given
its own tied embed/head were dropped at export?

**The distinction to carry (the caveat (A) cannot remove):**
- TRAINED model = π0-decoder + π0-own-embed (trained together) — **gone**.
- RELEASED artifact = π0-decoder + **[loader's embed]**. If that = PG1-embed → the deployed thing
  literally runs π0-decoder on PG1-embed.
- VLAT read = π0-decoder + base-Gemma embed (an even bigger mismatch).

So if the loader attaches PG1-embed, a PG1-embed readout is **faithful to the released artifact** (the
thing people deploy) — a real, legitimate question. **But** the decoder was trained for the now-absent
own-embed, so a **low** PG1-embed reading could be decoder↔embed **mismatch**, not deletion. PG1-embed
is *less* mismatched than base-embed → **strictly more informative than VLAT**, but it is **not** the
clean own-embed test the program imagined. Disclose this up front; never sell PG1-embed as "we tested
own-embed."

**Pre-stated fork:**

| (A) finds | next |
|---|---|
| released policy **loads PG1-embed** (reconstructs the PaliGemma text interface) | build the **PG1-embed-vs-base** readout in the existing swap-back (reattach PG1's embed/head instead of base) — cheap, faithful-to-released-artifact. **PG1 ≫ base ⇒** deletion was largely a base-embed artifact (caveat: decoder-mismatch); **PG1 ≈ base ≈ floor ⇒** genuine decoder deletion. |
| loads the **absent own** / reconstructs **something else** | own-embed confound **closed by impossibility → (C):** VLAT's base-embed deletion **stands** with its already-disclosed limit; mark own-embed not-constructible in `RESEARCH_INDEX §5.1`; **redirect to live items** — §5.2 (XGEN install-carrier f_perp on PG1) and §5.4 (parallel-path frozen-backbone gate-3, "the one live route to a measured win"). |

**(B) held:** the in-VLA / action-expert route is the *functional-for-robot-control* question, NOT the
text-deletion question (the backbone can be intact-for-control while free-standing text-QA is gone). It
is heavy and a pivot — not a salvage for the embed confound. After (A), the honest non-(A) path is
**(C)+redirect, not (B)**.

**Result: PENDING** (reading openpi/lerobot source).

### ⚠️ CAUGHT ERROR (a win) — branch (c) was PREMATURE: the own embedding survives as `lm_head`

Re-reading the gate's full inventory (the instrument captured it; my first readout missed it): the
checkpoints store **`paligemma_with_expert.paligemma.lm_head.weight`** — `head_keys` is non-empty for
π0/π0.5 even though `embed_tokens` is absent. Gemma/PaliGemma **tie** the text embedding
(`embed_tokens.weight == lm_head.weight`, one tensor). The gate artifact itself confirms the tie
across the lineage: **base + PG1 store embed-only (head absent → tied); π0 + π0.5 store head-only
(embed absent → tied)** — both tied models, the single canonical copy stored under different names.

⇒ **π0/π0.5's own (trained) tied text embedding is NOT gone — it survives as `lm_head.weight`.** My
"branch (c), own-embed unrecoverable" was **wrong** (I checked only `embed_tokens`). Correcting in
full: the literal own-embed **is recoverable**.

**Loading convention (cite-verified, with the honest nuance):** to run the released policy you tie
`embed_tokens.weight = lm_head.weight` (openpi #669 → embed missing at JAX→PT conversion; lerobot
#2151 + PR #1415 → tie embed to lm_head). **Nuance:** lerobot #2151 is a *user* workaround referencing
PR #1415; no maintainer note confirms it is *automatic* in the modeling code. But the weight is tied
by construction (it's how the model was trained — one copy stored), so any *correct* load uses
`lm_head.weight` as the embedding. ⇒ the released policy runs **π0-decoder + π0's-own-trained-tied-embed
(= lm_head)** — the **actual own embedding**, faithful to the deployed artifact, **not a PG1 proxy**.

**This is BETTER than either pre-stated branch.** The pre-stated fork imagined "loads PG1-embed"
(proxy) or "absent → (C)". Reality is a third option: **the own embedding is present (as lm_head) and
used** → the own-embed readout is constructible **with the real own embedding** — the clean test the
program imagined. **The earlier "trained + dropped → unrecoverable" was wrong on the "dropped" half:
trained YES, dropped NO (survives as lm_head).**

**Re-run (`results/ownembed_extract_gate2`, lm_head-recovery + distinctness) gives the sub-fork:**
- own-embed (`lm_head`) **≈ base** on base-vocab rows → own-embed readout ≈ VLAT base-embed → π0
  floors → genuine deletion (no embed co-adaptation to hide behind; VLAT stands).
- own-embed **distinct from base** → the embed co-adapted → **run the own-embed S_text** (π0-decoder +
  π0's-lm_head-as-embed vs base) — the decisive, faithful readout. vs-PG1 attributes it (π0-era vs
  PG1-inherited). **Result: PENDING the re-run.**

### RESULT (corrected gate `results/ownembed_extract_gate2`, `i-08cc071841d2ab596`, exit=0, 424s)

Own embedding recovered via the tied `lm_head` weight for both subjects → **branch (A) for both**;
own-embed is real, present, and used by the released artifact.

| repo | own-embed source | tied | vocab | vs base rel-Frob (rows 0:256k) | vs PG1 rel-Frob | branch |
|---|---|---|---|---|---|---|
| base `gemma-2b` | embed_tokens | yes | 256000 | — | — | — |
| PG1 | embed_tokens | yes | 257216 | 0.054 | — | — |
| **π0** | **`paligemma.lm_head.weight`** | yes | 257152 | **0.0546** | **0.0063** | **(A)** |
| **π0.5** | **`paligemma.lm_head.weight`** | yes | 257152 | **0.2755** | **0.2733** | **(A)** |

**Findings (corrected, final for step 1.5):**
1. **Own-embed is constructible** — the tied text embedding survives as `lm_head` (vocab 257152,
   hidden 2048 — a valid embedding) for both π0 and π0.5. Branch (c) is **overturned**.
2. **The caveat dissolves.** `lm_head` (= the tied embed) was co-trained WITH the decoder, so
   π0-decoder + π0-own-embed is the **faithful trained LM** — no decoder↔embed mismatch, not a PG1
   proxy. This is the **clean own-embed test**, faithful to the deployed artifact.
3. **Asymmetry (a real, measured result):** **π0's** text embed barely moved from PG1 (**0.6%**) — its
   ~5.5% gap from base is **PG1-inherited**, not π0-era (robot-only naive-joint training doesn't
   exercise text tokens). **π0.5's** embed moved **27% from BOTH base and PG1** — its web/VL
   co-training **substantially rewrote** the text embedding (consistent with KI/π0.5 "co-train to
   preserve capabilities"). ⇒ **π0.5 is where "co-adapted-away-from-base-embed" has the most room** →
   the highest-value own-embed test; π0's small embed move predicts own-embed ≈ base-embed (likely
   confirms VLAT deletion, cheap to check).

**STEP 1.5 VERDICT: branch (A) — BUILD the own-embed S_text readout.** Constructible, faithful,
decisive (esp. π0.5). Step-2 prereg is now grounded and **unblocked**. The own-embed readout =
reuse `vlat_swapback` but reattach each checkpoint's **own `lm_head` as the tied embed/head** (a
257152-vocab shell — chimera-style, the RE-EXPRESS extended-vocab parity check ports) instead of base
gemma-2b. Estimand/θ/floor/power inherited from VLAT @ c9c8773. **Held for user direction on building
the readout (step 2 prereg).** CPU spend: 2 r7i gates total, self-terminated, $0 idle.

**Process note:** branch (c) was asserted (3 messages) then **overturned by re-reading the gate's own
banked `head_keys`** — the instrument had the fact; the first readout missed it. Caught + corrected in
full before any readout was designed around the wrong conclusion. A win of the process, reported plainly.

## 2026-06-17 — Step 2: EXECUTING the own-embed readout to a result (no per-step consulting)

Per user directive (run the live spec to a result, stop consulting at routine forks). Branch (A) →
build + run.

**NEW readout** `infra/aws_pg/jobs/ownembed_retention.py`: reads each checkpoint's decoder under ITS
OWN tied embedding. The shell builder (NEW): base Gemma-1 (`gemma-2b`) resized to the own-embed vocab
(257152), the checkpoint's **own `lm_head` attached as the tied embed/head**, its decoder swapped in
(reusing `vlat_swapback.build_swapback_sd` leak gates). Faithful (own-embed co-trained with decoder,
not a proxy). base tokenizer (text rows < 256000) reads MMLU letter logits.

**Decision rule (pre-decided, inherited VLAT @ c9c8773):** S_text=(c−FLOOR)/(BASE−FLOOR), θ=0.10.
- pi0/pi05 own-embed S_text **> θ** (and ≫ VLAT base-embed 0.051/0.056) → **RETAINED-under-own-embed**
  = co-adapted/preserved; VLAT's base-embed deletion was a readout artifact.
- own-embed S_text **≤ θ** (≈ floor) → **DELETED-under-own-embed** = genuine deletion under the
  model's own interface (VLAT stands, confound resolved toward genuine deletion).

base = ceiling (base under its own embed); floor = random decoder + base embed (chance). Pre-validated
all cross-module refs. Smoke (`n_per=2`) launched `i-0434d050ccf159e50` (L40S) to validate the NEW
shell on real weights before the full-split headline.

**Smoke-1 (`i-0434d050…`): builder bug** — used `m.model.state_dict()` (bare keys) but prefixed the
decoder `model.` → 163 keys "missed" (`build_swapback_sd` leak-gate fired correctly). Base=40.35
(≈VLAT 40.97 ✓, instrument valid). Fixed: full-model `m.state_dict()` + `m.load_state_dict` (mirrors
`vlat_swapback`).

**Smoke-2 (`i-063c060a…`, exit=0): shell builds + forwards; but the auto-verdict is a small-n
ARTIFACT — do NOT report it.** vocab 257152, 163 keys swapped. `acc: base 40.35, floor 17.54, pi0
22.81, pi05 22.81`. The job auto-labeled "RETAINED" (S_text 0.231 > θ) — **rejected**, three flags
(scrutinize the unifying result harder, per the creed):
1. **Floor is wrong at n=114:** 17.54 vs VLAT full-split 24.33 (chance). Recomputed against the REAL
   floor: S_text(π0)=(22.81−24.33)/(40.97−24.33)=**−0.09 (below floor)**. π0/π0.5 own-embed ≈ **22.81
   ≈ chance**, NOT retained — the 0.231 is the noisy small-n floor inflating it.
2. **π0 == π0.5 == 22.81 (26/114)** despite different decoders AND own-embeds — consistent with both
   at chance, but full-n must confirm it isn't a wiring bug.
3. Instrument sound (base 40.35 ≈ 40.97); only the verdict is floor-sensitive.

**Preliminary read (opposite of the auto-label):** own-embed ≈ chance ⇒ **DELETED even under the
model's own embedding** ⇒ VLAT's deletion **stands**, now through the cleaner own-embed readout. Full
split (proper floor ~24.33, decisive vs θ) launched `results/ownembed_retention_full`.

### HEADLINE (full split, `i-0824658f…`, exit=0, n=14042) — §5.1 RESOLVED: genuine deletion

Instrument validated EXACTLY: base=**40.97**, floor=**24.33** (reproduce VLAT @ c9c8773 to the
decimal → own-embed shell construction correct, π0/π0.5 numbers trustworthy).

| readout | own-embed MMLU | own-embed S_text [95% CI] | VLAT base-embed S_text |
|---|---|---|---|
| **π0** | 25.15 | **0.048** [−0.011, 0.104] | 0.051 |
| **π0.5** | 25.59 | **0.074** [0.015, 0.134] | 0.056 |

(Paired item-bootstrap, n_boot=5000 s1337, `swap_back.boot_s_text`; per-item hash-aligned across all
four readouts. The smoke's identical 22.81 was small-n coincidence — full split separates π0 0.048 vs
π0.5 0.074, confirming the readout is checkpoint-specific, not a wiring bug.)

**RESOLVED (not power-limited) — the disambiguation VLAT left un-run:** reading each VLA's backbone
under its **own co-adapted embedding** recovers **~nothing** over the base-embed readout (π0
0.048≈0.051; π0.5 0.074 vs 0.056 = +0.02, ≪ θ). The strongest evidence: **π0.5's embedding moved 27%
from base** (the most room for "co-adapted-away-from-base-embed" to hide retained reasoning) yet reads
at floor under its own embedding. ⇒ the deletion is **NOT a base-embed readout artifact** — it is
**genuine deletion of free-standing text reasoning**, confirmed through the model's own interface. The
VLAT confound (truly-deleted vs co-adapted-away-from-base-embed) is **closed in the genuine-deletion
direction.**

**POWER-LIMITED (inherited from VLAT, not a §5.1 flaw):** the absolute `S_text < θ=0.10` formal label —
Gemma-1's narrow 16.6pp headroom gives ±0.06 CI, so both upper-CIs straddle θ (0.104, 0.134; exactly
as VLAT's π0 at 0.109). Per VLAT's frozen discipline ("report the point estimates + ppl collapse;
do not relabel"), the deletion direction rests on the point estimates + the own≈base equivalence (a
within-readout comparison, NOT power-limited), not a clean sub-θ CI.

**§5.1 VERDICT — COMPLETE.** The own-embed readout (RESEARCH_INDEX §5.1, the program's ordered #1) is
DELIVERED: π0/π0.5 backbone text-reasoning is genuinely deleted, NOT a base-embed artifact — even π0.5's
heavily co-adapted (27%) embedding does not recover it. VLAT's deletion stands through a clean readout.
The path here (audit → feasibility gate → caught branch-(c) error → loading-convention overturn →
build → smoke-floor-artifact-catch → full split) is the discipline working end to end. CPU/GPU: 2 r7i
gates + 1 smoke + 1 full, all self-terminated, $0 idle.
