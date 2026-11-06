Dated exploratory analysis, 2026-11-05, on the closed and unblinded M1 result (`verdict_m1.json`, `READ_head.md`). No rule here decides a headline.

# M1 reading control: does the reading of L04N3542− pick out that pole?

## The question

`READ_head.md` reads pole L04N3542− (layer 4, neuron 3542, negative sign) from its top contexts in `raw_examples_m1.md`:
its strongest positions are the tokens `erg`, `gent`, `-div`, `.prod`, `.Cross` in "divergence", "convergent", "cross
product", `numpy.prod`, and it is "a token-level feature that occurs in web, PDF and code documents alike". A reading of
top contexts can describe what any strongly active pole looks like (`12_SHAPING_NOTE.md` §3, §4 item 3). This control
reads five random layer-4 poles of matched strength beside it, blind to which label is which.

## Selection (from `studies/next/m1/banks/start_a/samples/contexts.jsonl`)

The file holds one row per grid pole (640 rows, 20 per layer), with `pole`, `max_abs` (the largest |a| over the
corpus for that sign), quantiles, and `topk`: the 50 strongest positions with `before`, `token`, `after`, `a`.

- Target: L04N3542−, `max_abs` 2.5264. Window, a factor of 2: [1.2632, 5.0529].
- The other 19 layer-4 grid poles, with `max_abs`: L04N802+ 2.2761, L04N802− 1.2708, L04N2801+ 2.3223, L04N2801− 1.5039,
  L04N3542+ 2.7241, L04N3936+ 1.0515 (outside), L04N3936− 1.9778, L04N5845+ 1.0244 (outside), L04N5845− 2.4270,
  L04N6289+ 3.0024, L04N6289− 1.7270, L04N6542+ 1.0265 (outside), L04N6542− 3.6057, L04N7402+ 1.1077 (outside),
  L04N7402− 1.8217, L04N7919+ 1.9642, L04N7919− 2.3451, L04N10274+ 1.3159, L04N10274− 1.8760. Fifteen qualify; the
  factor did not need widening.
- `default_rng(0).choice(15, 5, replace=False)` over the fifteen in file order gave indices 7, 6, 3, 4, 9:
  **L04N6289+, L04N5845−, L04N2801−, L04N3542+, L04N6542−**. One of them, L04N3542+, is the opposite sign of the
  target's own neuron; the draw is kept as it fell.
- The six (five in draw order, then the target) were shuffled with `default_rng(1).permutation(6)` and labelled A to F.
  The script (`select_and_blind.py`, in the session scratchpad, reproduced below under Method) wrote the top-20 contexts
  of each label without pole names or activation values, and wrote the map to a separate file that was not opened until
  the six sentences below were written and committed.

**Blinding was partial.** The reader (this agent) knew the target's tokens from the brief and from `READ_head.md`
before reading. Recognizing the target among A to F is therefore not evidence of anything. The test is whether the five
other sentences are as specific as the target's.

## Six blind sentences (top-20 contexts of each label, written before the map was opened)

- **A.** The token that completes formal-methods and safety-engineering terms — " verification", " refinement",
  " validation", " specifications", "ritical" in "safety-critical", " methods" in "formal methods" — in papers and
  calls for papers on formal verification of safety-critical systems; a topic-level feature with a few outliers
  (" Pad" in "Launch Pad", "och" in "Grady Booch", " VH" in VHDL).
- **B.** The second token of consumer software and service names — " Music" in "Apple Music", "mail" in "Gmail",
  "Drive" in "OneDrive", "rello" in "Trello", "Telegram" — in web text and one Python scope string that list apps and
  cloud services; a token-level feature for app and service names.
- **C.** Tokens in cryptocurrency and blockchain text — " Coin" in CoinMarketCap, Coin Center, CoinGPT, CoinEx;
  " Silk" in Silk Road; " Exodus"; "amoto" in Nakamoto; "/state" in state-channel URLs; crypto figures' names — with
  a few code tokens ("helpers" in an import path, `_Address` in Python type stubs); a topic-level crypto feature.
- **D.** No single topic: three token families — "it" in "Prioritize/Prioritise" (and "itet" in Georgian "Prioriteti"),
  "keywords"/"stopwords"/"Keyword"/Ukrainian "слова" in "Ключові слова", and " Hot" in casino slot names — plus
  "ilight"/"lig" in misspelled "highlight", across web text, Python code and non-English text.
- **E.** Word-pieces of the div-/-ergent family — "erg" and "-div" in "divergence", "divergent", "KL-divergence",
  "φ-divergences", "neuro-divergent"; "gent" in "divergent"/"convergent" plate boundaries; "ver" in "converged" — and of
  products: ".cross(" in C# code, "numpy.prod", "Cross Product", plus " logarith" in "logarithm"; spread over math text,
  geology, code and everyday prose; a token-level feature.
- **F.** The brand name Motorola — "ola" after "Motor" and the whole token " Motorola" — in web text about mobile phones
  and two-way radios, with one outlier (" HTC"); a single-name token-level feature.
