CHECKER: CK-3 lens-fit   WAVE: W2   VERDICT: PASS
EVIDENCE: studies/stagediff/results/w2/fit-C0a/1/out/metrics.json:readouts.fit — n_prompts=32, max_seq_len=128, dim_batch=32, source_layers=[0..34], stages 16/32; skip_first (16) and target_layer (35) not banked as numbers, reconstructable from the vendored jlens defaults and N_LAYERS.
EVIDENCE: readouts.fit.stats — all 35 layers finite in C0a and C0b, no NaN/Inf.
EVIDENCE: readouts.fit.stats.{32,33,34}.diag_mean — C0a 1.126/1.112/1.043, C0b 1.131/1.117/1.044, inside 0.5–1.5; the curve rises monotonically 0.108 → 1.17 then settles.
EVIDENCE: infra/pg/stagediff_lens.py:78-81 — unembed = lm_head(ln_f(h))[..., :151669] of the one loaded member (same checkpoint as the fit).
EVIDENCE: controls.fit_corpus vs controls.trace_corpus — fit split train sha 707ea59c… (both cells), trace split validation sha 2ca99dba… (both cells); halves disjoint (sha256_used 4f52b789… vs b1bfae4d…, zero window/document overlap); contamination 0 of 793.
FLAG DETAIL: No failure; skip_first/target_layer rest on code defaults and the banked doc_window_index lists all 64 windows rather than the half's 32.
FIX: Bank the resolved skip_first, target_layer and the half's own window index in readouts.fit.
(Explore subagent, 2026-09-05T03:47Z; saved verbatim, condensed. RESPONSE: banking added to stagediff_fit the same hour (commit below); cells C0a/C0b/C1..C4 carry the reconstructable defaults, later cells the numbers.)
