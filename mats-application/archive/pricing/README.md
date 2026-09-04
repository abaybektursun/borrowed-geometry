# PRICING — the training-cost structure of what LLMs learn, forget, and re-learn

**Started 2026-08-30.** Question: can training cost be measured per learned object — "it takes X
to learn/break/restore Y, and 10X for Y1" — and does the price structure separate object kinds
(fact / skill / format-interface / trait) where definitions cannot?

Motivating in-house results (artifacts, older models): MCQ readout destroyed while cloze finds
content 85–88% intact (REPRICE); relearning restores MCQ +80.7% while cloze never moves;
engineered unlearning restored at 375 examples / rank 64 vs incidental forgetting >1,000–10,000 /
rank ≥512 (W18); relearning savings vs scratch (W17). The open instruments per the 2026-08-30
scoop sweep: the 2-D recovery surface (examples × rank), the engineered-vs-incidental head-to-head,
dual behavioral readouts through a relearning curve.

Files:
- `PAPERS.md` — every paper found in the 2026-08-30 sweeps (11 search lanes), annotated. §0 is the
  price-ladder-at-a-glance table; §1–§16 the full catalogue.
- `../SCOOP_SWEEP_2026-08-30.md` — REPRICE-line scoop verdicts (what is taken vs open).
- `../ONTOLOGY_SWEEP_2026-08-30.md` — skill/knowledge/interface characterization state.

Status: all 11 search lanes landed and folded into PAPERS.md (160 distinct arXiv IDs, machine-
checked complete). Open next steps: (1) source-verify the ~25 [u]-flagged IDs before any enter
application text; (2) draft the 16-hour spec on the open cell — one model, one axis, learn/break/
restore priced across object kinds.

Rule (house): every number in these docs is agent-abstract-level (the agent confirmed the paper
says roughly this), NOT source-certified; re-verify each figure at the paper before citing onward.
Items flagged [u] were not even abstract-checked.
