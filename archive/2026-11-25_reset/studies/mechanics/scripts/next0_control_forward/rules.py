"""Rules of the control forward, as data. DRAFT, NOT FROZEN: the line below was set without control data (CONSOLIDATION section 7.6); before
any compute this study still needs its literature search, its already-done audit and its line frozen on control data. This file shows the
shape a study takes on infra/neurons (items, rules as data, a short verdict), not a pre-registration.
E_kind = (D_kind - D_A) / s, in units of s (the scale: a neuron's larger per-pole 99.9th percentile of |a|, run 1's signatures.npz).
"""
LINE = 0.05                       # units of s; NEXT item 0: "within 0.05 of the repeated pass's"
N_TOP = 100                       # run 1's R2 and R3 read the top 100 above the E line
KNOWN_TOL = 0.01                  # E_repeat reproduces run 1's E (same seeds, same rows): median |difference| / median |E| over the + family
SCREEN_GATES = ("known_activation", "identity", "sequences", "selection")
LABELS = {"holds": "reads repeats: the repeat excess exceeds the predictable pass's by more than 0.05",
          "refuted": "refuted: the predictable non-repeating pass's excess is within 0.05 of the repeat's, or above it",
          "not separated": "not separated"}
RULES = {"R0+": {"family": +1, "kind": "natural", "holds": LINE, "refuted": LINE, "needs": SCREEN_GATES + ("known_E", "family")},
         "R0-": {"family": -1, "kind": "natural", "holds": LINE, "refuted": LINE, "needs": SCREEN_GATES + ("known_E", "family")}}
REPORTED = ("shuffled", "reversed")   # the same difference for these passes, reported beside the rule and not read
