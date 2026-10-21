# Checkers (SPEC_D1 §9.6)

Read-only, non-blocking sanity checks after each wave, run as Opus agents only, never more than two at once. A checker
reads the spec, the journal, the data contract, the code and the OPEN banks (discovery sets, S/S_gate draw, W1 and W3
manifests and samples); it never opens a sealed confirmation output (W2-C explanations, texts, probe scores; W4; W5)
before W5, and says "deferred to W5" where a check would need one. It writes `checks/<waves>.md` with a summary table
(check, verdict pass/flag/deferred, one line), evidence per question, and ranked flags with the exact fix each needs.
The lead answers each flag in a dated journal entry (accepted with the fix, or declined with the reason).

| report | waves | run | flags |
|---|---|---|---|
| `W1-W3.md` | W0–W3 and the explain side of W2-C | 2026-10-21, 16:55–17:15Z | 12 (2 high, 2 medium, 8 low); answered in the journal entry of 2026-10-21 18:00Z |
