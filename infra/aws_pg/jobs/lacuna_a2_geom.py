"""LACUNA Arm 2d — text-geometry preservation across the gemma-2b → PG1 install (W8-analogue).

Estimand (spec §2.2): per decoder layer, the top-k principal-subspace overlap between the
activation Gram of BASE gemma-2b and of PG1-under-a-blank-image on MATCHED wikitext windows,
normalised into P = (ov − FLOOR)/(CEILING − FLOOR) with
  CEILING = base split-half self-overlap  (the same model against itself, half the tokens each)
  FLOOR   = window-PERMUTED pairing       (base window w vs PG1 window π(w), π a derangement)
VOID if the CEILING − FLOOR band's lower-CI ≤ 0 (§6.2) — a floor with no ceiling decides nothing.

Alignment discipline: BOTH models see the IDENTICAL token ids. The window text is tokenized once
with the PG1 processor's tokenizer; PG1 runs the blank-image forward and the capture is sliced to
the located TEXT block (never the 256 image tokens — that would confound the comparison with an
image-token subspace); gemma-2b is fed the same ids directly. Instrument: the invcore-FUNC
`q_proj` forward-pre-hook contract (the post-input_layernorm residual), REUSED.

  ./infra/aws_pg/pg run infra.aws_pg.jobs.lacuna_a2_geom --type g6e.2xlarge --no-weights \
      --s3-prefix results/lacuna_a2_geom --budget-min 90
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

N_LAYERS = 18
D = 2048


def _topk_basis(gram, k):
    """Top-k eigenvector basis of a PSD Gram (fp64, descending eigenvalue)."""
    import numpy as np
    w, V = np.linalg.eigh(np.asarray(gram, dtype=np.float64))
    order = np.argsort(w)[::-1][:k]
    return V[:, order]


class _TextCapture:
    """Per-layer fp64 Gram of the q_proj INPUT, restricted to a token slice."""

    def __init__(self, layers):
        self.layers = layers
        self.sl = None
        self.gram = {L: None for L in range(len(layers))}
        self.n = {L: 0 for L in range(len(layers))}
        self._h = []

    def _mk(self, L):
        def pre_hook(_m, args):
            import torch
            x = args[0]
            if self.sl is not None:
                x = x[:, self.sl[0]:self.sl[1], :]
            flat = x.reshape(-1, x.shape[-1]).double()
            g = (flat.transpose(0, 1) @ flat).cpu().numpy()
            self.gram[L] = g if self.gram[L] is None else self.gram[L] + g
            self.n[L] += int(flat.shape[0])
            return None
        return pre_hook

    def __enter__(self):
        for L, layer in enumerate(self.layers):
            self._h.append(layer.self_attn.q_proj.register_forward_pre_hook(self._mk(L)))
        return self

    def __exit__(self, *exc):
        for h in self._h:
            h.remove()
        self._h = []

    def reset(self):
        self.gram = {L: None for L in self.gram}
        self.n = {L: 0 for L in self.n}


def main():
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-windows", type=int, default=24)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--perm-seed", type=int, default=20260727)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()
    import numpy as np
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM

    from infra.aws_pg.jobs.invariant_core_func import _blank_image, _locate_text_block
    from infra.pg import lacuna_core as LC
    from infra.pg import lacuna_shell as LS
    from infra.pg.w8_weight_activation import subspace_overlap

    assert torch.cuda.is_available(), "lacuna_a2_geom needs GPU"
    device = "cuda"
    t0 = time.time()
    rep = {"object": "lacuna_a2_geom_v1", "n_windows": a.n_windows, "window": a.window,
           "topk": a.topk, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    per_layer = {}
    rep["per_layer"] = per_layer

    def _w():
        (out / "metrics.json").write_text(json.dumps(rep, indent=2, default=str))
    _w()

    pg1, proc = LS.load_pg1(device=device)
    tok = proc.tokenizer
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    blank = _blank_image(128)

    windows = []
    for start in range(0, ids.size(0), a.window):
        chunk = ids[start:start + a.window]
        if chunk.size(0) < 64:
            continue
        windows.append(tok.decode(chunk.tolist()))
        if len(windows) >= a.n_windows:
            break
    assert len(windows) == a.n_windows, f"only {len(windows)} windows"
    rep["n_windows_built"] = len(windows)

    # ---- PG1 (blank image), per window, text positions only ------------------------------
    from infra.pg.inherit_pg1 import decoder_layers
    pg1_layers = decoder_layers(pg1)
    pg1_bases, base_bases, base_half_bases = [], [], []
    win_ids_all = []
    cap = _TextCapture(pg1_layers)
    with cap:
        for wtxt in windows:
            win_ids = tok(wtxt, return_tensors="pt", add_special_tokens=False).input_ids[0]
            inp = proc(text=[wtxt], images=[blank], return_tensors="pt", padding=False).to(device)
            pos = _locate_text_block(inp["input_ids"][0], win_ids)
            n_text = int(win_ids.shape[0])
            cap.reset()
            cap.sl = (pos, pos + n_text)
            with torch.inference_mode():
                pg1(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                    pixel_values=inp["pixel_values"].to(torch.bfloat16))
            assert all(cap.n[L] == n_text for L in range(N_LAYERS)), \
                f"capture length {cap.n[0]} ≠ text tokens {n_text}"
            pg1_bases.append({L: _topk_basis(cap.gram[L], a.topk) for L in range(N_LAYERS)})
            win_ids_all.append(win_ids)
    del pg1, pg1_layers
    torch.cuda.empty_cache()
    print(f"[A2D] PG1 grams done ({len(pg1_bases)} windows)", flush=True)
    _w()

    # ---- base gemma-2b on the IDENTICAL token ids -----------------------------------------
    g1 = AutoModelForCausalLM.from_pretrained(
        LS.GEMMA1_REPO, torch_dtype=torch.bfloat16, device_map=device,
        attn_implementation="eager").eval()
    g1_layers = g1.model.layers
    assert len(g1_layers) == N_LAYERS, f"gemma-2b has {len(g1_layers)} layers"
    cap2 = _TextCapture(g1_layers)
    with cap2:
        for win_ids in win_ids_all:
            ii = win_ids.unsqueeze(0).to(device)
            n_text = int(win_ids.shape[0])
            half = n_text // 2
            cap2.reset(); cap2.sl = None
            with torch.inference_mode():
                g1(input_ids=ii, attention_mask=torch.ones_like(ii))
            base_bases.append({L: _topk_basis(cap2.gram[L], a.topk) for L in range(N_LAYERS)})
            # split-half CEILING: the SAME forward, first vs second half of the token positions
            cap2.reset(); cap2.sl = (0, half)
            with torch.inference_mode():
                g1(input_ids=ii, attention_mask=torch.ones_like(ii))
            first = {L: _topk_basis(cap2.gram[L], a.topk) for L in range(N_LAYERS)}
            cap2.reset(); cap2.sl = (half, n_text)
            with torch.inference_mode():
                g1(input_ids=ii, attention_mask=torch.ones_like(ii))
            second = {L: _topk_basis(cap2.gram[L], a.topk) for L in range(N_LAYERS)}
            base_half_bases.append((first, second))
    del g1
    torch.cuda.empty_cache()
    print("[A2D] base grams done", flush=True)
    _w()

    # ---- the three statistics per layer ---------------------------------------------------
    rng = np.random.default_rng(a.perm_seed)
    nW = len(windows)
    perm = rng.permutation(nW)
    while any(perm == np.arange(nW)):                 # a derangement: no window paired with itself
        perm = rng.permutation(nW)
    rep["derangement"] = perm.tolist()

    pooled = {"ov": [], "ceiling": [], "floor": []}
    for L in range(N_LAYERS):
        ov = [subspace_overlap(base_bases[w][L], pg1_bases[w][L]) for w in range(nW)]
        ce = [subspace_overlap(base_half_bases[w][0][L], base_half_bases[w][1][L]) for w in range(nW)]
        fl = [subspace_overlap(base_bases[w][L], pg1_bases[perm[w]][L]) for w in range(nW)]
        ovm, cem, flm = float(np.mean(ov)), float(np.mean(ce)), float(np.mean(fl))
        band = LC.boot_diff_ci(ce, fl, n_boot=a.n_boot, seed=L)
        P = LC.preservation_P(ovm, flm, cem)
        pb = LC.boot_diff_ci(ov, fl, n_boot=a.n_boot, seed=100 + L)
        per_layer[str(L)] = {
            "overlap": ovm, "ceiling": cem, "floor": flm, "P": P,
            "band_gap": band["diff"], "band_lo95": band["lo95"],
            "band_void": bool(band["lo95"] <= 0),
            "P_label": ("VOID" if band["lo95"] <= 0 else LC.band_label_P(P, None, None)),
            "ov_minus_floor": pb["diff"], "ov_minus_floor_lo95": pb["lo95"], "p_le0": pb["p_le0"],
            "n_windows": nW}
        pooled["ov"].append(ovm); pooled["ceiling"].append(cem); pooled["floor"].append(flm)
        print(f"[A2D] L{L:02d} ov={ovm:.4f} ceil={cem:.4f} floor={flm:.4f} P={P:.3f} "
              f"void={per_layer[str(L)]['band_void']}", flush=True)
        _w()

    ovm, cem, flm = (float(np.mean(pooled[k])) for k in ("ov", "ceiling", "floor"))
    pool_band = LC.boot_diff_ci(pooled["ceiling"], pooled["floor"], n_boot=a.n_boot, seed=999)
    pool_p = LC.preservation_P(ovm, flm, cem)
    pool_test = LC.boot_diff_ci(pooled["ov"], pooled["floor"], n_boot=a.n_boot, seed=1999)
    rep["pooled"] = {"overlap": ovm, "ceiling": cem, "floor": flm, "P": pool_p,
                     "band_gap": pool_band["diff"], "band_lo95": pool_band["lo95"],
                     "band_void": bool(pool_band["lo95"] <= 0),
                     "P_label": ("VOID" if pool_band["lo95"] <= 0
                                 else LC.band_label_P(pool_p, None, None)),
                     "T11_p_le0": pool_test["p_le0"],
                     "ov_minus_floor": pool_test["diff"], "ov_minus_floor_lo95": pool_test["lo95"]}
    rep["elapsed_s"] = round(time.time() - t0, 1)
    _w()
    print("LACUNA_A2_GEOM_OK", json.dumps(rep["pooled"], default=str), flush=True)


if __name__ == "__main__":
    main()
