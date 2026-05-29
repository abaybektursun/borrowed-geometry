# GPU policy: B200 first (newest = most price-efficient), H200 fallback.
"""Modal app — C5: Gemma Scope applicability check (gate G0, unlocks W4).

Spec: research/2026-05-26_paligemma_before_after_interp_spec.md
  §3  "Gemma Scope dependency (verify at G0)" + C5 (§4)
  §7 W4 "SAE quality acceptance ... Use loss-recovered, *not* zero-ablation"
  §8  gate G0 / G2

Confirms off-the-shelf Gemma Scope JumpReLU SAEs (google/gemma-scope-2b-pt-res):
  1. reconstruct gemma-2-2b (the LM "before") at the published quality, and
  2. are applicable to PaliGemma 2's LM (the "after").

Metrics (per model), all at the SAE's exact residual-stream layer:
  * FVU / explained variance        — Gemma Scope secondary fidelity metric
  * CE-loss-recovered               — splice recon into forward; recover the
                                      clean→mean-ablation loss gap (NOT zero-abl)
  * L0                              — mean active latents per token

This is an APPLICABILITY / quality-control check (spec hard-rule 4): if PG2-LM
reconstructs worse than gemma-2-2b we REPORT it as an applicability observation,
not as the study's emergent-feature result.

Run:
    modal run -m infra.modal_pg_c5::discover      # list residual SAEs, pick one
    modal run -m infra.modal_pg_c5::c5            # full C5 on both models
"""
from __future__ import annotations

import json
import os

import modal

from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret, research_image

APP_NAME = "pg-c5-gemma-scope"
app = modal.App(APP_NAME, secrets=[hf_secret])

# Text corpus for harvesting residual activations. Gemma Scope's SAE-quality
# numbers (paper §4.1 + Neuronpedia dashboards) are reported on the Gemma
# pretraining distribution — the Pile (monology/pile-uncopyrighted). We use the
# same so the FVU / delta-CE land on the published band rather than a shifted
# distribution. Streamed (the Pile is 335 GB). Special tokens masked when scoring
# (paper protocol: mask BOS/EOS/pad).
CORPUS = ("monology/pile-uncopyrighted", None)
CORPUS_STREAMING = True
N_SEQS = 256          # a few hundred sequences (paper uses 2048; this is a QC check)
SEQ_LEN = 512         # tokens per sequence


# ---------------------------------------------------------------------------
# Discovery — list the real residual SAEs and pin the chosen one (hard-rule 3).
# CPU only; pure HF metadata.
# ---------------------------------------------------------------------------

@app.function(image=research_image, volumes=VOLUMES, timeout=900, cpu=2.0)
def discover_remote() -> dict:
    os.chdir("/repo")
    from infra.pg.gemma_scope import list_residual_saes, pick_mid_residual_sae

    all_saes = list_residual_saes()
    chosen = pick_mid_residual_sae(width="16k", target_layer=12, target_l0=70)
    layers = sorted({c.layer for c in all_saes})
    widths = sorted({c.width for c in all_saes})
    print(f"[C5] residual SAEs: {len(all_saes)} files; layers={layers}; widths={widths}")
    print(f"[C5] chosen: {chosen}")
    return {
        "n_saes": len(all_saes),
        "layers": layers,
        "widths": widths,
        "l0_buckets_layer12_16k": sorted(
            c.average_l0 for c in all_saes if c.layer == 12 and c.width == "16k"
        ),
        "chosen": {
            "layer": chosen.layer, "width": chosen.width,
            "average_l0": chosen.average_l0, "rel_path": chosen.rel_path,
        },
    }


# ---------------------------------------------------------------------------
# Shared measurement core (no Modal dep): harvest residual stream, run the SAE,
# compute FVU / L0, and CE-loss-recovered via splice + mean-ablation.
# ---------------------------------------------------------------------------

def _tokenize_corpus(tokenizer, n_seqs: int, seq_len: int):
    """Deterministic fixed-size token batch from a public corpus.

    Streams when the source is large (the Pile is 335 GB → never materialize it).
    Takes the first ``n_seqs`` documents long enough to fill ``seq_len`` tokens, so
    the batch is fully populated (no mostly-pad rows skewing the token counts)."""
    from datasets import load_dataset

    name, config = CORPUS
    ds = load_dataset(name, config, split="train", streaming=CORPUS_STREAMING)
    texts = []
    for row in ds:                                   # deterministic order; no shuffle
        t = row["text"].strip()
        if len(t) > 800:                             # ~>=200 tokens → fills seq_len
            texts.append(t)
        if len(texts) >= n_seqs:
            break
    if len(texts) < n_seqs:
        raise RuntimeError(f"Only gathered {len(texts)}/{n_seqs} docs from {name}.")
    enc = tokenizer(
        texts, return_tensors="pt", padding="max_length",
        truncation=True, max_length=seq_len,
    )
    return enc["input_ids"], enc["attention_mask"]


def _special_token_mask(input_ids, attention_mask, tokenizer):
    """Mask out pad + BOS + EOS (Gemma Scope eval protocol §4.1)."""
    import torch
    keep = attention_mask.bool().clone()
    for tid in (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id):
        if tid is not None:
            keep &= input_ids != tid
    return keep


def measure(causal_lm, tokenizer, sae, layers, layer_idx, device):
    """Run the three forward passes and return the C5 metrics dict.

    causal_lm: a *CausalLM* (has .lm_head + logits) so we can read CE loss.
    layers:    the Gemma2 decoder layers ModuleList of THIS model.
    """
    import torch
    import torch.nn.functional as F

    from infra.pg.gemma_scope import ResidualHarvest

    input_ids, attn = _tokenize_corpus(tokenizer, N_SEQS, SEQ_LEN)
    input_ids, attn = input_ids.to(device), attn.to(device)
    keep = _special_token_mask(input_ids, attn, tokenizer).to(device)
    sae = sae.to(device)

    target_layer = layers[layer_idx]
    # gemma-2 vocab is 256k → full-set logits would be ~100s of GB. Stream the
    # forward in mini-batches and accumulate CE incrementally (logits for one
    # micro-batch only ever live on-device).
    MICRO = 8

    def ce_loss(splice_fn=None):
        """Token-weighted mean next-token CE over kept (non-special) positions,
        streamed in micro-batches. splice_fn maps hidden_states -> replacement
        (None = clean forward)."""
        handle = None
        if splice_fn is not None:
            def hook(module, args, output):
                hs = output[0] if isinstance(output, tuple) else output
                new = splice_fn(hs).to(hs.dtype)
                if isinstance(output, tuple):
                    return (new,) + tuple(output[1:])
                return new
            handle = target_layer.register_forward_hook(hook)
        tot_ce = torch.zeros((), device=device, dtype=torch.float64)
        tot_n = torch.zeros((), device=device, dtype=torch.float64)
        try:
            for s in range(0, input_ids.shape[0], MICRO):
                ids = input_ids[s : s + MICRO]
                am = attn[s : s + MICRO]
                with torch.inference_mode():
                    logits = causal_lm(input_ids=ids, attention_mask=am).logits
                lg = logits[:, :-1, :].float()
                tgt = ids[:, 1:]
                m = keep[s : s + MICRO][:, 1:]
                ce = F.cross_entropy(
                    lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none"
                ).reshape(tgt.shape)
                tot_ce += (ce * m).sum().double()
                tot_n += m.sum().double()
                del logits, lg, ce
        finally:
            if handle is not None:
                handle.remove()
        return (tot_ce / tot_n).item()

    # --- 1) Harvest clean residual stream for FVU / L0 (kept positions only) ---
    # Streamed: collect per-micro-batch kept activations on CPU (256k×512 acts at
    # 2304-d is ~1GB fp32, but we only keep masked tokens).
    X_chunks = []
    with ResidualHarvest(layers, layer_idx) as h:
        for s in range(0, input_ids.shape[0], MICRO):
            ids = input_ids[s : s + MICRO]
            am = attn[s : s + MICRO]
            with torch.inference_mode():
                causal_lm(input_ids=ids, attention_mask=am)
            acts = h.captured                          # (b, T, d_model)
            if acts.shape[-1] != sae.d_model:
                raise RuntimeError(
                    f"SAE d_model={sae.d_model} != residual width {acts.shape[-1]} at "
                    f"layer {layer_idx} — Gemma Scope SAE incompatible with this model. CRASH."
                )
            k = keep[s : s + MICRO].reshape(-1)
            X_chunks.append(acts.reshape(-1, acts.shape[-1])[k].float())
    X = torch.cat(X_chunks, 0)                          # (N_tok, d_model)
    flat_keep = keep.reshape(-1)
    mean_act_global = X.mean(0)                          # for FVU denominator + mean-ablation

    # FVU + L0 streamed over rows so the (N_tok × d_sae) latent tensor never
    # fully materializes. FVU = sum||x-recon||^2 / sum||x-mean||^2.
    num = torch.zeros((), device=device, dtype=torch.float64)
    den = torch.zeros((), device=device, dtype=torch.float64)
    l0_sum = torch.zeros((), device=device, dtype=torch.float64)
    SAE_BS = 4096
    for s in range(0, X.shape[0], SAE_BS):
        xb = X[s : s + SAE_BS]
        recon_b, fb = sae(xb)
        num += ((xb - recon_b) ** 2).sum().double()
        den += ((xb - mean_act_global) ** 2).sum().double()
        l0_sum += (fb != 0).sum().double()
    fvu_val = (num / den).item()
    l0_val = (l0_sum / X.shape[0]).item()

    # Mean activation (over kept tokens) for the mean-ablation floor.
    mean_act = mean_act_global.to(device)

    # --- 2) CE loss: clean, SAE-spliced, mean-ablated ---
    L_clean = ce_loss(None)
    # Splice the SAE reconstruction back in at every position (recompute per token).
    L_recon = ce_loss(lambda hs: sae.decode(sae.encode(hs.float())))
    # Mean-ablation floor (spec: NOT zero-ablation): replace residual with its mean.
    L_mean = ce_loss(lambda hs: mean_act.expand_as(hs).float())

    gap = L_mean - L_clean
    loss_recovered = (L_mean - L_recon) / gap if abs(gap) > 1e-9 else float("nan")

    return {
        "n_tokens_scored": int(flat_keep.sum().item()),
        "fvu": fvu_val,
        "explained_variance": 1.0 - fvu_val,
        "l0": l0_val,
        "ce_clean": L_clean,
        "ce_sae_spliced": L_recon,
        "ce_mean_ablated": L_mean,
        "delta_ce": L_recon - L_clean,            # Gemma Scope primary fidelity metric
        "loss_recovered": loss_recovered,         # spec metric (mean-abl gap)
    }


# ---------------------------------------------------------------------------
# GPU run — both models with the SAME SAE.
# ---------------------------------------------------------------------------

@app.function(image=research_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=3600)
def run_c5() -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    import torch
    from transformers import (
        AutoTokenizer,
        Gemma2ForCausalLM,
        PaliGemmaForConditionalGeneration,
    )

    from infra.pg.entities import ENTITIES, resolve_submodule_paths
    from infra.pg.gemma_scope import (
        JumpReLUSAE,
        pick_mid_residual_sae,
        resolve_gemma2_layers,
    )

    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    chosen = pick_mid_residual_sae(width="16k", target_layer=12, target_l0=70)
    sae = JumpReLUSAE.from_repo(chosen, dtype=torch.float32)
    print(f"[C5] gpu={gpu} torch={torch.__version__}")
    print(f"[C5] SAE {chosen} d_model={sae.d_model} d_sae={sae.d_sae}")

    out: dict = {
        "gpu": gpu,
        "torch": torch.__version__,
        "sae": {
            "repo": "google/gemma-scope-2b-pt-res",
            "layer": chosen.layer, "width": chosen.width,
            "average_l0": chosen.average_l0, "rel_path": chosen.rel_path,
            "d_model": sae.d_model, "d_sae": sae.d_sae,
        },
        "corpus": {"name": CORPUS, "n_seqs": N_SEQS, "seq_len": SEQ_LEN},
    }

    # --- gemma-2-2b (the LM "before") ---
    g2_repo = ENTITIES["L0"].repo_id
    g2_rev = ENTITIES["L0"].revision
    tok = AutoTokenizer.from_pretrained(g2_repo, revision=g2_rev)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    g2 = Gemma2ForCausalLM.from_pretrained(
        g2_repo, revision=g2_rev, torch_dtype=torch.bfloat16,
        device_map=device, attn_implementation="eager",
    ).eval()
    g2_layers = resolve_gemma2_layers(g2)
    print(f"[C5] gemma-2-2b layers={len(g2_layers)} hidden={g2.config.hidden_size}")
    out["gemma_2_2b"] = measure(g2, tok, sae, g2_layers, chosen.layer, device)
    out["gemma_2_2b"]["n_layers"] = len(g2_layers)
    print(f"[C5] gemma-2-2b: {json.dumps(out['gemma_2_2b'], indent=2)}")
    del g2
    torch.cuda.empty_cache()

    # --- PaliGemma 2's LM (the "after") — text-only forward (parity note) ---
    pg_repo = ENTITIES["PG"].repo_id
    pg = PaliGemmaForConditionalGeneration.from_pretrained(
        pg_repo, torch_dtype=torch.bfloat16, device_map=device,
        attn_implementation="eager",
    ).eval()
    paths = resolve_submodule_paths(pg)        # {'language_model': 'model.language_model', ...}
    print(f"[C5] PG2 submodules: {paths}")
    # Address the LM submodule, then build a CausalLM view that has an lm_head so
    # we can read CE loss. PG2's lm_head lives at the top level (`pg.lm_head`).
    lm = pg.model.language_model               # Gemma2Model (decoder stack, no head)
    pg_layers = resolve_gemma2_layers(lm)
    print(f"[C5] PG2-LM layers={len(pg_layers)} hidden={lm.config.hidden_size}")

    # Wrap: a thin CausalLM that runs the PG2 decoder + PG2 lm_head on text ids.
    class _PGTextCausalLM(torch.nn.Module):
        def __init__(self, decoder, lm_head):
            super().__init__()
            self.decoder = decoder
            self.lm_head = lm_head

        def forward(self, input_ids=None, attention_mask=None):
            h = self.decoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            from types import SimpleNamespace
            return SimpleNamespace(logits=self.lm_head(h))

    pg_causal = _PGTextCausalLM(lm, pg.lm_head).eval()
    # Same tokenizer family: PG2's text tokenizer IS Gemma 2's. Use the gemma-2-2b
    # tokenizer (already loaded) for identical tokenization across both models (C2 parity).
    out["paligemma2_lm"] = measure(pg_causal, tok, sae, pg_layers, chosen.layer, device)
    out["paligemma2_lm"]["n_layers"] = len(pg_layers)
    out["paligemma2_lm"]["submodule_paths"] = paths
    print(f"[C5] PG2-LM: {json.dumps(out['paligemma2_lm'], indent=2)}")

    return out


@app.function(image=research_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def _persist(result: dict) -> str:
    os.chdir("/repo")
    from pathlib import Path
    p = Path("/vol/results/c5/gemma_scope_applicability.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2))
    VOLUMES["/vol/results"].commit()
    return str(p)


# ---------------------------------------------------------------------------
# Local entrypoints.
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def discover():
    """List the repo's residual SAEs and print the chosen mid-depth one."""
    print(json.dumps(discover_remote.remote(), indent=2))


@app.local_entrypoint()
def c5():
    """Full C5: run the SAME Gemma Scope SAE on gemma-2-2b and PG2-LM."""
    res = run_c5.remote()
    path = _persist.remote(res)
    res["_saved_to"] = path
    print(json.dumps(res, indent=2))
