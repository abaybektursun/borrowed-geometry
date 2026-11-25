# Chapter 19 — A second witness

> *A single system, however carefully studied, is a single system. Part III's dissociation could be a
> quirk of PaliGemma 2 — of this architecture, this fine-tune, this task. The strongest thing you can
> do for a surprising finding is to look for it again somewhere it has no business being related: a
> **second witness** in a different system. This chapter reports one — an earlier line of work on small,
> non-language toy models — where the same holds/does split appears. We present it for exactly what it
> is: corroboration from a different domain, with its own limits, not an independent confirmation of the
> specific numbers.*

---

## Why a second witness matters

Two witnesses who don't know each other and tell the same story are worth far more than one witness who
tells it twice. In science, a phenomenon that recurs in an *unrelated* system is much harder to dismiss
as an artifact of the first system's idiosyncrasies — the two systems share the phenomenon but not the
confounds.

> **The question this chapter earns.** Is "encoded ≠ used / holds ≠ does" a fact about *PaliGemma 2*,
> or a fact about *trained networks*? One system can't tell you. A second, very different one can start
> to.

The honest answer this chapter can give is: *the split shows up again, in a system with almost nothing
in common with PaliGemma 2* — which raises our confidence that the spine is a property of learned
computation, not of one model. We will be careful not to over-read it.

---

## The other system: frozen toys

The earlier work (the "borrowed-geometry" line) studied a deliberately different setting: small models
on algorithmic and control toy tasks — things like bracket-matching (Dyck), associative recall, and
simple control policies — often with a *pretrained transformer frozen* and used as a fixed substrate
for a new task. Different scale (millions, not billions of parameters), different tasks (algorithmic,
not natural language), different setup (frozen substrate, not full fine-tune). About the only thing
shared with Part III is the *question*: when you reuse pretrained structure, what transfers — and what
only *looks* like it transfers?

That shared question is enough to make it a witness.

---

## What the second witness saw

Two findings from that work line up directly with the spine — and one is a particularly clean version
of the fault line.

**1. Decodability decoupled from success (the fault line, again).** A property could be **decoded** from
the frozen substrate's representations at high fidelity — *whether or not the model actually succeeded
at the task.* In one case a representational read-out succeeded at ~0.94 (a CCA-style decode)
essentially **independent of** whether the system solved the problem. That is *encoded ≠ used* in a
non-language toy: the information is present (decodable) and not the thing producing success. A probe-style
decode is a holds-side instrument here too, and here too it reads green regardless of the does-side
outcome.

**2. "Importance transfers, function does not."** When the pretrained geometry — the *arrangement* and
the directions that looked important — was borrowed into the new task, the **importance structure**
came along while the **function** did not. Borrowing the representation did not borrow the capability.
That is the holds/does split stated in the vocabulary of transfer: holds (importance, geometry) is
portable; does (function) is not.

```
   WITNESS 1: PaliGemma 2              WITNESS 2: frozen toys
   (10⁹ params, vision+language,       (10⁶ params, algorithmic/control,
    full fine-tune)                     frozen substrate)
   ───────────────────────────        ───────────────────────────────
   HOLDS  features/geometry      ✓     importance/geometry transfers   ✓
          preserved (0.93)             decode persists (~0.94)
   ─────────── fault line ───────     ─────────── fault line ───────────
   DOES   capability gone        ✗     function does NOT transfer       ✗
          (swap-localized)             (decode is success-INDEPENDENT)
   ───────────────────────────        ───────────────────────────────
        same fault line, two systems sharing no architecture/scale/task
        → corroborates the PATTERN (not the numbers)
```

> **Idea box.** Same shape, different system. In a billion-parameter vision-language model, fine-tuning
> preserves the held representation while rewriting the function (Part III). In a million-parameter
> frozen toy, transfer carries the held importance/geometry while the function fails to come along, and
> a high-fidelity decode persists independent of success. Two systems that share no architecture, scale,
> or task — and the *same* fault line between what's held and what's done. The witness corroborates the
> spine, not the digits.

> **Convince yourself.** Why is a 0.94 decode that is *independent of task success* stronger evidence
> for "encoded ≠ used" than a 0.94 decode on a model that succeeds? *(Because success-independence rules
> out "the decode works because the model is using it" — the information is decodable even when it
> demonstrably isn't producing the behavior. The decoupling is the whole point: decodability that
> floats free of success is decodability that isn't being *used*.)*

---

## The buried body: a second witness corroborates the *pattern*, not the *numbers*

> **Buried body.** It is tempting to present the toy results as a *replication* of Part III — same
> result, twice, therefore solid. That would overclaim, and the book's discipline (Chapter 21) forbids
> it. The two systems differ so much that the *specific quantities* don't transfer and shouldn't be
> compared digit-to-digit: a 0.93 here and a 0.94 there are not "the same number replicated," and the
> toy work predates some of our measurement conventions (it uses earlier metric definitions). What
> transfers is the **pattern** — *held survives, done does not; decodable floats free of used.* A second
> witness raises confidence in the *phenomenon's generality* while saying little about the *magnitudes*.
> Treat it as: "the spine is probably about learned computation, not about one model," and **not** as
> "the Part III numbers reproduce." Those are different strengths of claim, and conflating them is
> exactly the kind of inflation Chapter 21 is about.

So we log the second witness at its true weight: *consistent-with*, cross-domain, encouraging — not
*predicted-by*, not a numeric replication. It moves the spine from "a property of PaliGemma 2" toward "a
property of trained networks," and that is a real and valuable move, made without pretending it's more.

> **Trap box.** "It replicated in another system, so the finding is confirmed." Two cautions: (i) the
> *pattern* recurred, the *numbers* did not — different system, different metrics; (ii) two witnesses
> with a *shared bias* (both are *our* studies, sharing some methods and priors) are not fully
> independent. A second witness strengthens generality; it does not substitute for independent
> replication by others. We'd welcome the third witness we can't yet supply.

---

## What two witnesses together do (and don't) buy

- **They buy generality of the pattern.** Holds/does and encoded/used now have evidence in two
  unrelated systems — more likely a feature of learned computation than an artifact of one.
- **They do not buy magnitude.** Nothing here says the *size* of the dissociation is universal; the
  fault-line width varied even *within* PaliGemma 2 (vision narrow, language wide — Ch 11). Across
  systems, expect it to vary more.
- **They do not buy independence.** Both witnesses are ours. The honest next step is replication by
  others, and the predictions of Chapter 20 are written to make that possible.

> **Spine callback.** The same spine — held survives, done does not; decodable ≠ used — speaks through a
> second, unrelated system. That raises our confidence that the measure-is-not-the-mechanism gap is a
> property of trained networks, not of one model — *as a pattern*, carefully not *as a set of numbers.*

> **Spine callback (closing).** One witness is a finding; two unrelated witnesses make it a candidate
> law. But candidate is the right word — and the next chapter does the thing a trustworthy book must:
> states plainly what we still *don't* know, and which experiments would prove us wrong.
