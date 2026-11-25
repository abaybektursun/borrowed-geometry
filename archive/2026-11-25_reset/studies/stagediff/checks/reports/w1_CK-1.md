CHECKER: CK-1 forward-parity   WAVE: W1   VERDICT: PASS
EVIDENCE: studies/stagediff/results/w1/bat-{C0,C1}/2/out/samples/B1-beh__clean.jsonl:all 255 lines — hash sets identical; C0 bos_present false and no id 151645 at position 0 anywhere, C1 bos_present true and prompt_ids == [151645] + C0.prompt_ids for every shared hash (0 mismatches).
EVIDENCE: studies/stagediff/results/w1/bat-C0/2/out/manifest.json: bos_id null, dtype bfloat16, prefix_vocab_sha256 b10aff50… vs bat-C1 bos_id 151645, same dtype and same prefix sha — BOS differs only at H1 by design, equal within H3/H4/H5/H5′ (asserted at stagediff_models.py).
EVIDENCE: infra/pg/stagediff_models.py:164-175 — _encode builds LEFT padding, _call_kwargs passes content_position_ids (BOS gets position 0) plus use_cache=False.
EVIDENCE: infra/aws_pg/jobs/_stagediff_shared.py:41 — next_token_logits(prompts)[:, :V_SHARED] (151669) before argmax; max top_id over all 510 records 133362; logits_to_keep=1 (matrix_forward.py:191).
EVIDENCE: infra/pg/stagediff_lens.py:224,235,81 — residual capture .float(), lens_logits x=h.float() before transport, unembed slices [..., :V_SHARED] and returns fp32; model bf16.
FLAG DETAIL: None — unembed casts the fp32 residual to the head's bf16 for ln_f+lm_head (deliberate: lens and behaviour share the head arithmetic).
FIX: None required; optionally say in the stagediff_lens.py docstring that the unembed matmul runs at head dtype with fp32 output.
(Explore subagent, 2026-09-05T02:40Z; saved verbatim, condensed paths.)
