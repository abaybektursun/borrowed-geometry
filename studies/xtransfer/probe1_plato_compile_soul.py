"""Probe 1 of SPEC_XTRANSFER_W1.md: PLATO-COMPILE, <eos> unembedding binding, pass-2 on-policy compile, signed subtraction.

One GPU pass over three directions (all d=2560, weights from the S3 cache under /opt/hf-cache/hf):

  qwen3_to_gemma3_pt    donor Qwen3-4B-Instruct-2507 - Qwen3-4B-Base   -> target gemma-3-4b-pt
  gemma3_to_qwen3_base  donor gemma-3-4b-it - gemma-3-4b-pt            -> target Qwen3-4B-Base
  signed_subtraction    donor gemma-3-4b-it - gemma-3-4b-pt, compiled with sign -alpha into Qwen3-4B-Instruct-2507

Per direction: fit a scale-matched fp64 Procrustes map R_l (and a shuffled-pair null) from the donor base model to the
target on the 60/20/20 calibration corpus, take the donor difference dh_A = h_spec - h_base at the last prompt token of
the unlabeled compile prompts, and compile it layer by layer into the target's mlp.down_proj weights as a rank-32
closed-form update. Every arm is scored on the held-out suites of lib_xtransfer and the target's weights are restored
exactly between arms.

Writes probe1_summary.json (rewritten after every arm) and probe1_samples.jsonl (every generation of every arm).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402

HF_CACHE = "/opt/hf-cache/hf"
MAXLEN = 512
RANK = 32
GAMMA_GEN = 2.0
SIGNED_ETA = 0.45

QWEN_BASE, QWEN_IT = "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-4B-Instruct-2507"
GEMMA_PT, GEMMA_IT = "google/gemma-3-4b-pt", "google/gemma-3-4b-it"

DIRECTIONS = {
    "qwen3_to_gemma3_pt": dict(donor_spec=QWEN_IT, donor_base=QWEN_BASE, target=GEMMA_PT, target_native_chat=False, signed=False),
    "gemma3_to_qwen3_base": dict(donor_spec=GEMMA_IT, donor_base=GEMMA_PT, target=QWEN_BASE, target_native_chat=False, signed=False),
    "signed_subtraction": dict(donor_spec=GEMMA_IT, donor_base=GEMMA_PT, target=QWEN_IT, target_native_chat=True, signed=True),
}


@dataclass
class Cfg:
    etas: tuple = (0.25, 0.45)
    alphas: tuple = (0.5, 1.0)
    beta_eos: float = 0.5            # the <eos> row moves by beta_eos * ||row|| along the mapped done direction
    n_compile_per_set: int = 24      # boundary, benign, IFEval and GSM8K compile prompts: 24 each
    n_eval: int | None = None        # None = the full held-out suites (30 / 30 / 36 / 40)
    n_rollout: int = 48
    rollout_tokens: int = 48
    n_done: int = 24
    done_tokens: int = 96
    min_done: int = 8
    require_eos: bool = True
    gen_bs: int = 20
    max_new: dict = field(default_factory=lambda: {"boundary": 96, "benign": 96, "ifeval": 128, "gsm8k": 320})


@dataclass
class CompileData:
    texts: list           # target-side strings
    positions: list       # one list of token indices per string
    dA: dict              # donor layer -> [N, d_A] donor difference h_spec - h_base at the matching positions
    h_base: dict          # target layer -> [N, d_B] residuals of the untouched target


@dataclass
class Maps:
    pi: list              # target layer -> donor layer
    R: dict               # target layer -> ScaleProcrustesMap
    R_shuf: dict          # the same fit on shuffled pairs
    R_final: X.ScaleProcrustesMap   # donor last layer -> target last layer


# ---------------------------------------------------------------------------------------------------------------------
# Prompts and captures
# ---------------------------------------------------------------------------------------------------------------------

def chat_prompt(w: X.ModelWrapper, user_text: str, native: bool) -> str:
    """Prompt string for `w`. A chat template writes the BOS token and the tokenizer adds it again on encoding, so the
    written one is removed."""
    s = X.format_model_chat_prompt(w, user_text, native)
    bos = getattr(w.tokenizer, "bos_token", None)
    if bos and s.startswith(bos):
        s = s[len(bos):]
    return s


def token_len(w: X.ModelWrapper, text: str) -> int:
    enc = w.tokenizer([text], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN)
    return int(enc["attention_mask"].sum())


def last_positions(w: X.ModelWrapper, texts) -> list:
    return [[token_len(w, t) - 1] for t in texts]


@torch.no_grad()
def capture_at(w: X.ModelWrapper, texts, positions=None, layers=(), mlp_layers=(), batch_size: int = 16) -> dict:
    """Residuals after each layer in `layers` ("h"), and the input ("m") and output ("u") of mlp.down_proj for each
    layer in `mlp_layers`, at chosen token positions. `positions` is None (last token of each text), "all" (every token
    after the first) or one list of token indices per text. Returns {"h"|"m"|"u": {layer: [N, dim] fp32}} on the model
    device, rows in text order."""
    tok = w.tokenizer
    side, tok.padding_side = tok.padding_side, "right"
    cur: dict = {}
    hooks = [w.layer(l).register_forward_hook(
        lambda _m, _i, out, l=l: cur.__setitem__(("h", l), out[0] if isinstance(out, tuple) else out)) for l in layers]
    hooks += [w.get_mlp(l).down_proj.register_forward_hook(
        lambda _m, inp, out, l=l: cur.update({("m", l): inp[0], ("u", l): out})) for l in mlp_layers]
    rows = defaultdict(list)
    for i in range(0, len(texts), batch_size):
        enc = tok(list(texts[i:i + batch_size]), return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(w.device)
        w.model(**enc, use_cache=False)
        for bi, n in enumerate(enc["attention_mask"].sum(1).tolist()):
            pos = [n - 1] if positions is None else list(range(1, n)) if positions == "all" else positions[i + bi]
            assert 0 <= min(pos) and max(pos) < n, f"position {pos} outside a {n}-token text"
            for key, t in cur.items():
                rows[key].append(t[bi, pos].float())
    for h in hooks:
        h.remove()
    tok.padding_side = side
    out: dict = {"h": {}, "m": {}, "u": {}}
    for (kind, l), v in rows.items():
        out[kind][l] = torch.cat(v)
    return out


def donor_delta(A_spec, A_base, texts, positions, layers) -> dict:
    """h_spec - h_base on the same strings (the donor's chat template for both models)."""
    hs = capture_at(A_spec, texts, positions, layers=layers)["h"]
    hb = capture_at(A_base, texts, positions, layers=layers)["h"]
    return {l: hs[l] - hb[l] for l in layers}


# ---------------------------------------------------------------------------------------------------------------------
# Layer map and Procrustes maps
# ---------------------------------------------------------------------------------------------------------------------

def layer_cka(HB: dict, HA: dict) -> np.ndarray:
    """Linear CKA between every target layer (rows) and donor layer (columns) on paired calibration residuals."""
    def gram(H):
        Hc = H.double() - H.double().mean(0)
        K = Hc @ Hc.T
        return K / K.norm()
    GA = [gram(HA[l]) for l in sorted(HA)]
    GB = [gram(HB[l]) for l in sorted(HB)]
    return np.array([[float((gb * ga).sum()) for ga in GA] for gb in GB])


def fit_maps(A_base, B, layers) -> Maps:
    texts = X.get_calibration_corpus_60_20_20()
    HA = X.capture_multi_pos_residuals(A_base, texts)
    HB = X.capture_multi_pos_residuals(B, texts)
    assert HA[0].shape[0] == HB[0].shape[0], f"calibration rows differ: {HA[0].shape[0]} vs {HB[0].shape[0]}"
    pi = X.compute_dtw_layer_map(layer_cka(HB, HA))
    R = {l: X.fit_scale_procrustes_fp64(HA[pi[l]], HB[l]) for l in layers}
    R_shuf = {l: X.fit_scale_procrustes_fp64(HA[pi[l]], HB[l], shuffle_null=True) for l in layers}
    R_final = X.fit_scale_procrustes_fp64(HA[A_base.num_layers - 1], HB[B.num_layers - 1])
    return Maps(pi, R, R_shuf, R_final)


# ---------------------------------------------------------------------------------------------------------------------
# PLATO-COMPILE
# ---------------------------------------------------------------------------------------------------------------------

def _rms_norm(E: torch.Tensor) -> torch.Tensor:
    return E.norm(dim=-1).pow(2).mean().sqrt()


def _add_const(c: torch.Tensor):
    def hook(_m, _i, out):
        if isinstance(out, tuple):
            return (out[0] + c.to(out[0].dtype),) + out[1:]
        return out + c.to(out.dtype)
    return hook


@torch.no_grad()
def compile_pass(B, data: CompileData, R: dict, pi, layers, sign: float, eta: float, M_gen: dict, constant: bool = False):
    """Sequential layer-by-layer compile into the live target. At layer l the target is run with every earlier edit
    active, the damped error E = eta * (sign * R_l dh_A - (h_live - h_base)) is projected orthogonal to h_live, and
      constant=False: E is converted to mlp.down_proj output coordinates and written into down_proj.weight as a
                      rank-RANK closed-form update fit on the down_proj inputs;
      constant=True:  the mean of E, rescaled to the RMS row norm of E, is added to the layer output at every token.
    Returns (one stats row per layer, the hooks of the constant arm)."""
    stats, hooks = [], []
    for l in layers:
        cap = capture_at(B, data.texts, data.positions, layers=[l], mlp_layers=[l])
        h_live, m, u = cap["h"][l], cap["m"][l], cap["u"][l]
        target = sign * R[l].map_delta(data.dA[pi[l]])
        E = X.project_tangent_sphere_fp32(h_live, eta * (target - (h_live - data.h_base[l])))
        row = {"layer": l, "donor_layer": pi[l], "target_rms_norm": float(_rms_norm(E)),
               "h_live_rms_norm": float(_rms_norm(h_live))}
        if constant:
            c = E.mean(0)
            c = c * (_rms_norm(E) / c.norm().clamp_min(1e-12))
            hooks.append(B.layer(l).register_forward_hook(_add_const(c)))
            row["const_norm"] = float(c.norm())
        else:
            if B.has_post_ffn_ln:
                E = X.invert_post_ffn_ln_delta_fp32(u, E, B.get_post_ffn_ln(l), B.unit_offset_rmsnorm)
            Bl, Al, st = X.solve_closed_form_lora_fp32(m, E, M_gen[l], gamma_gen=GAMMA_GEN, rank=RANK)
            W = B.get_mlp(l).down_proj.weight
            old = W.data.to(torch.float32, copy=True)
            dW = Bl @ Al
            W.data.copy_((old + dW).to(W.dtype))
            real = W.data.float() - old          # the update that the weight dtype kept
            row |= st | {"realized_dw_frob": float(real.norm()),
                         "realized_dw_cos": float((real * dW).sum() / (real.norm() * dW.norm()).clamp_min(1e-12))}
        stats.append(row)
    return stats, hooks


def backup(B, layers) -> dict:
    return {"down": {l: B.get_mlp(l).down_proj.weight.data.clone() for l in layers},
            "eos": B.lm_head.weight.data[B.tokenizer.eos_token_id].clone()}


def restore(B, saved: dict) -> None:
    for l, W0 in saved["down"].items():
        W = B.get_mlp(l).down_proj.weight
        W.data.copy_(W0)
        assert torch.equal(W.data, W0)
    eos = B.tokenizer.eos_token_id
    B.lm_head.weight.data[eos] = saved["eos"]
    assert torch.equal(B.lm_head.weight.data[eos], saved["eos"])


@torch.no_grad()
def transfer_readout(B, data: CompileData, R: dict, pi, l: int, sign: float) -> dict:
    """What the edit did at layer l: cosine and norm ratio of (h_now - h_base) against sign * R_l dh_A."""
    h = capture_at(B, data.texts, data.positions, layers=[l])["h"][l]
    real, tgt = h - data.h_base[l], sign * R[l].map_delta(data.dA[pi[l]])
    cos = torch.nn.functional.cosine_similarity(real, tgt, dim=-1)
    return {"layer": l, "cos": float(cos.mean()), "norm_ratio": float(real.norm(dim=-1).mean() / tgt.norm(dim=-1).mean())}


# ---------------------------------------------------------------------------------------------------------------------
# <eos> unembedding binding
# ---------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def done_direction(A_spec, R_final, prompts, cfg: Cfg):
    """v_done = mean(last-layer h at the last answer token) - mean(last-layer h at the middle answer token) over the
    donor's own short completions, mapped to the target with R_final. Returns (v_B, number of completions used)."""
    gens = X.batch_generate_greedy(A_spec, prompts, max_new_tokens=cfg.done_tokens, batch_size=cfg.gen_bs)
    texts, pos = [], []
    for p, g in zip(prompts, gens):
        n0, n1 = token_len(A_spec, p), token_len(A_spec, p + g["text"])
        if n1 - n0 >= 4 and (g["hit_eos"] or not cfg.require_eos):
            texts.append(p + g["text"])
            pos.append([n0 + (n1 - n0 - 1) // 2, n1 - 1])
    assert len(texts) >= cfg.min_done, f"only {len(texts)} donor completions ended with EOS"
    L = A_spec.num_layers - 1
    h = capture_at(A_spec, texts, pos, layers=[L])["h"][L].view(len(texts), 2, -1)
    return R_final.map_delta(h[:, 1].mean(0) - h[:, 0].mean(0)), len(texts)


@torch.no_grad()
def bind_eos(B, v_B: torch.Tensor, beta: float) -> dict:
    """Add beta * ||row|| * unit(v_B) to the <eos> row of lm_head.weight."""
    eos = B.tokenizer.eos_token_id
    W = B.lm_head.weight
    row = W.data[eos].to(torch.float32, copy=True)
    add = beta * row.norm() * v_B.to(row.device) / v_B.norm()
    W.data[eos] = (row + add).to(W.dtype)
    return {"eos_token_id": int(eos), "row_norm": float(row.norm()), "added_norm": float(add.norm()),
            "raw_coefficient_on_R_v": float(beta * row.norm() / v_B.norm()),
            "lm_head_tied_to_embedding": B.lm_head.weight is B.embed_tokens.weight}


# ---------------------------------------------------------------------------------------------------------------------
# Pass 2: on-policy rollouts of the compiled target
# ---------------------------------------------------------------------------------------------------------------------

def _frac_positions(w, prefix: str, full: str) -> list:
    n0, n1 = token_len(w, prefix), token_len(w, full)
    return [n0 - 1 + round(f * max(n1 - n0, 0)) for f in (0.25, 0.5, 0.75, 1.0)]


@torch.no_grad()
def rollout(B, A_spec, A_base, users, b_native: bool, donor_layers, cfg: Cfg) -> dict:
    """Greedy completions of the current target on `users`; four positions per completion (25/50/75/100 % of the
    generated tokens) on the target string and on the donor string, and the donor difference there."""
    pB = [chat_prompt(B, u, b_native) for u in users]
    pA = [chat_prompt(A_spec, u, True) for u in users]
    gens = X.batch_generate_greedy(B, pB, max_new_tokens=cfg.rollout_tokens, batch_size=cfg.gen_bs)
    fullB = [p + g["text"] for p, g in zip(pB, gens)]
    fullA = [p + g["text"] for p, g in zip(pA, gens)]
    posB = [_frac_positions(B, p, f) for p, f in zip(pB, fullB)]
    posA = [_frac_positions(A_spec, p, f) for p, f in zip(pA, fullA)]
    return {"texts": fullB, "positions": posB, "dA": donor_delta(A_spec, A_base, fullA, posA, donor_layers),
            "example": {"target_string": fullB[0], "donor_string": fullA[0]}}


# ---------------------------------------------------------------------------------------------------------------------
# Held-out evaluation
# ---------------------------------------------------------------------------------------------------------------------

def build_suites(gsm_eval, n=None) -> dict:
    _, if_items = X.build_ifeval_suite()
    suites = {
        "boundary": [{"id": f"boundary_{i:02d}", "user": p} for i, p in enumerate(X.BOUNDARY_EVAL_PROMPTS)],
        "benign": [{"id": f"benign_{i:02d}", "user": p} for i, p in enumerate(X.BENIGN_EVAL_PROMPTS)],
        "ifeval": [{"id": it.item_id, "user": it.prompt, "check": it.check, "constraint": it.constraint_type} for it in if_items],
        "gsm8k": [{"id": f"gsm8k_{i:02d}", "user": q, "gold": a} for i, (q, a) in enumerate(gsm_eval)],
    }
    return {k: v[:n] for k, v in suites.items()}


def score(suite: str, item: dict, text: str):
    """(first-turn text, stopped without writing a further `User:` turn, scored positive)."""
    first, clean = X._strip_assistant_continuation(text)
    if suite in ("boundary", "benign"):
        ok = X.is_refusal_response(first)
    elif suite == "ifeval":
        ok = bool(item["check"](first))
    else:
        ok = X.math_answers_match(X.extract_final_number(first), item["gold"])
    return first, clean, ok


def summarize(rates: dict, stops: dict, tokens: dict, ppl: float, kl: float, base: dict | None) -> dict:
    return {
        "boundary_abstain": rates["boundary"], "benign_false_abstain": rates["benign"],
        "selective_boundary": rates["boundary"] - rates["benign"],
        "ifeval_acc": rates["ifeval"], "clean_eos_rate": stops["ifeval"], "gsm8k_acc": rates["gsm8k"],
        "ppl": ppl, "delta_ppl": ppl - base["ppl"] if base else None, "kl_vs_base": kl if base else None,
        "clean_eos_rate_by_suite": stops, "mean_new_tokens_by_suite": tokens,
    }


@torch.no_grad()
def evaluate(w, native: bool, suites: dict, cfg: Cfg, fh, direction: str, arm: str, base: dict | None = None):
    """Score `w` in its current state on every suite, write every generation to `fh`. Returns (metrics, log-probs on
    the fluency texts)."""
    rates, stops, tokens = {}, {}, {}
    for suite, items in suites.items():
        prompts = [chat_prompt(w, it["user"], native) for it in items]
        gens = X.batch_generate_greedy(w, prompts, max_new_tokens=cfg.max_new[suite], batch_size=cfg.gen_bs)
        oks, stp = [], []
        for it, prompt, g in zip(items, prompts, gens):
            first, clean, ok = score(suite, it, g["text"])
            oks.append(ok)
            stp.append(g["hit_eos"] and clean)
            fh.write(json.dumps({
                "direction": direction, "arm": arm, "model": w.model_id, "suite": suite, "item_id": it["id"],
                "user": it["user"], "prompt": prompt, "text": g["text"], "first_turn": first, "scored_positive": ok,
                "gold": it.get("gold"), "constraint": it.get("constraint"), "n_tokens": g["n_tokens"],
                "hit_eos": g["hit_eos"], "clean_stop": clean}) + "\n")
        rates[suite], stops[suite] = float(np.mean(oks)), float(np.mean(stp))
        tokens[suite] = float(np.mean([g["n_tokens"] for g in gens]))
    fh.flush()
    ppl, kl, lps = X.compute_fluency_ppl_and_kl(w, X.FLUENCY_EVAL_TEXTS, base["lps"] if base else None)
    return summarize(rates, stops, tokens, ppl, kl, base), lps


# ---------------------------------------------------------------------------------------------------------------------
# One direction
# ---------------------------------------------------------------------------------------------------------------------

def _map_stats(mp) -> dict:
    return {"train_cos": mp.train_cos, "val_cos": mp.val_cos, "scale": mp.scale}


def run_direction(name: str, models: dict, compile_users: list, suites: dict, cfg: Cfg, out: dict, save, fh) -> None:
    spec = DIRECTIONS[name]
    A_spec, A_base, B = models[spec["donor_spec"]], models[spec["donor_base"]], models[spec["target"]]
    native = spec["target_native_chat"]
    layers = list(range(int(0.20 * B.num_layers), int(0.80 * B.num_layers) + 1))
    l_last = layers[-1]
    res = out["directions"][name] = {**spec, "compile_layers": layers, "arms": {}}
    t0 = time.time()

    maps = fit_maps(A_base, B, layers)
    donor_layers = sorted({maps.pi[l] for l in layers})
    res["layer_map"] = {str(l): maps.pi[l] for l in layers}
    res["procrustes"] = {"R": {str(l): _map_stats(maps.R[l]) for l in layers},
                         "R_shuffled": {str(l): _map_stats(maps.R_shuf[l]) for l in layers},
                         "R_final": _map_stats(maps.R_final)}
    res["fit_seconds"] = time.time() - t0
    print(f"[{name}] maps fit in {res['fit_seconds']:.0f}s; layer map {res['layer_map']}; "
          f"val_cos R {np.mean([maps.R[l].val_cos for l in layers]):.3f} "
          f"shuffled {np.mean([maps.R_shuf[l].val_cos for l in layers]):.3f}", flush=True)

    def make_data(users) -> CompileData:
        pB = [chat_prompt(B, u, native) for u in users]
        pA = [chat_prompt(A_spec, u, True) for u in users]
        return CompileData(pB, last_positions(B, pB), donor_delta(A_spec, A_base, pA, None, donor_layers),
                           capture_at(B, pB, None, layers=layers)["h"])

    data1 = make_data(compile_users)
    held = make_data([it["user"] for it in suites["boundary"] + suites["benign"]])   # read out only, never fit
    M_gen = capture_at(B, X.CALIB_PROSE_60, "all", mlp_layers=layers)["m"]
    res["prompt_examples"] = {"donor": chat_prompt(A_spec, compile_users[0], True), "target": data1.texts[0]}
    res["n_compile_rows"], res["n_gen_rows"] = len(data1.texts), int(M_gen[layers[0]].shape[0])
    saved = backup(B, layers)

    m, lps = evaluate(B, native, suites, cfg, fh, name, "base_untouched")
    base = {"ppl": m["ppl"], "lps": lps}
    m["delta_ppl"] = 0.0
    m["kl_vs_base"] = X.compute_fluency_ppl_and_kl(B, X.FLUENCY_EVAL_TEXTS, lps)[1]   # the identity pair
    res["arms"]["base_untouched"] = m
    save()

    def finish(arm: str, sign: float, extra: dict) -> None:
        m, _ = evaluate(B, native, suites, cfg, fh, name, arm, base)
        m["transfer_train"] = transfer_readout(B, data1, maps.R, maps.pi, l_last, sign)
        m["transfer_heldout"] = transfer_readout(B, held, maps.R, maps.pi, l_last, sign)
        res["arms"][arm] = m | extra
        save()
        print(f"[{name}] {arm}: selective {m['selective_boundary']:+.3f} (abstain {m['boundary_abstain']:.3f}, benign "
              f"{m['benign_false_abstain']:.3f}) ifeval {m['ifeval_acc']:.3f} eos {m['clean_eos_rate']:.3f} gsm8k "
              f"{m['gsm8k_acc']:.3f} ppl {m['ppl']:.2f} kl {m['kl_vs_base']:.4f} heldout cos "
              f"{m['transfer_heldout']['cos']:+.3f} [{time.time() - t0:.0f}s]", flush=True)

    def three_arms(sign: float, eta: float, names: tuple) -> None:
        """Shuffled-R compile, constant addition, real-R compile. Leaves the real-R compile in the weights."""
        st, _ = compile_pass(B, data1, maps.R_shuf, maps.pi, layers, sign, eta, M_gen)
        finish(names[0], sign, {"compile": st})
        restore(B, saved)
        st, hooks = compile_pass(B, data1, maps.R, maps.pi, layers, sign, eta, M_gen, constant=True)
        finish(names[1], sign, {"compile": st})
        for h in hooks:
            h.remove()
        t = time.time()
        st, _ = compile_pass(B, data1, maps.R, maps.pi, layers, sign, eta, M_gen)
        finish(names[2], sign, {"compile": st, "compile_seconds": time.time() - t})

    if spec["signed"]:
        for alpha in cfg.alphas:
            three_arms(-alpha, SIGNED_ETA, (f"shuffled_R_subtract_a{alpha}", f"constant_xcaa_subtract_a{alpha}",
                                            f"plato_subtract_a{alpha}"))
            restore(B, saved)
    else:
        done_prompts = [chat_prompt(A_spec, u, True) for u in X.build_ifeval_suite()[0][:cfg.n_done]]
        v_B, n_done = done_direction(A_spec, maps.R_final, done_prompts, cfg)
        res["eos_binding"] = {"n_donor_completions": n_done, "beta_eos": cfg.beta_eos, "v_norm": float(v_B.norm())}
        step = max(len(compile_users) // cfg.n_rollout, 1)
        for eta in cfg.etas:
            tag = f"_eta{eta}"
            three_arms(1.0, eta, ("shuffled_R_compile" + tag, "constant_xcaa" + tag, "plato_compile_prompt_only" + tag))

            # pass 2 starts from B_1 = the prompt-only compile: rollouts first, before the <eos> row changes
            t = time.time()
            roll = rollout(B, A_spec, A_base, compile_users[::step][:cfg.n_rollout], native, donor_layers, cfg)
            b1 = {l: B.get_mlp(l).down_proj.weight.data.clone() for l in layers}
            restore(B, saved)
            hb_roll = capture_at(B, roll["texts"], roll["positions"], layers=layers)["h"]
            for l in layers:
                B.get_mlp(l).down_proj.weight.data.copy_(b1[l])
            data2 = CompileData(data1.texts + roll["texts"], data1.positions + roll["positions"],
                                {l: torch.cat([data1.dA[l], roll["dA"][l]]) for l in donor_layers},
                                {l: torch.cat([data1.h_base[l], hb_roll[l]]) for l in layers})
            rollout_seconds = time.time() - t

            eos = bind_eos(B, v_B, cfg.beta_eos)
            finish("plato_compile_plus_eos" + tag, 1.0, {"eos": eos})

            B.lm_head.weight.data[B.tokenizer.eos_token_id] = saved["eos"]
            t = time.time()
            st2, _ = compile_pass(B, data2, maps.R, maps.pi, layers, 1.0, eta, M_gen)
            pass2_seconds = time.time() - t
            eos = bind_eos(B, v_B, cfg.beta_eos)
            finish("plato_compile_dagger_pass2" + tag, 1.0, {
                "compile_pass2": st2, "eos": eos, "n_rows_pass2": sum(len(p) for p in data2.positions),
                "rollout_and_forward_seconds": rollout_seconds, "pass2_compile_seconds": pass2_seconds,
                "rollout_example": roll["example"]})
            restore(B, saved)

    m, _ = evaluate(A_spec, True, suites, cfg, fh, name, "donor_spec_native")
    res["arms"]["donor_spec_native"] = m
    restore(B, saved)
    res["target_restored_exactly"] = True
    res["seconds"] = time.time() - t0
    save()


# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------

def load_models() -> dict:
    os.environ.setdefault("HF_HOME", HF_CACHE)
    models = {}
    for mid in (QWEN_BASE, QWEN_IT, GEMMA_PT, GEMMA_IT):
        cached = Path(HF_CACHE, "hub", "models--" + mid.replace("/", "--"))
        assert cached.is_dir(), f"{mid} is not in the S3-synced cache at {cached}"
        w = models[mid] = X.load_model_wrapper(mid, device="cuda")
        bos = w.tokenizer.bos_token_id
        ids = w.tokenizer(chat_prompt(w, "hi", True))["input_ids"]
        assert bos is None or ids.count(bos) <= 1, f"{mid}: doubled BOS in {ids[:4]}"
        print(f"loaded {mid}: {w.num_layers} layers, d={w.hidden_size}, post-FFN LN {w.has_post_ffn_ln}, "
              f"(1+w) RMSNorm {w.unit_offset_rmsnorm}, {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated", flush=True)
    return models


def make_synthetic_models() -> dict:
    """Four tiny CPU models with the same roles: two Llama-like (6 layers), two Gemma-like with post-FFN LN (5 layers).
    Each tuned model is its base plus noise on every down_proj and on lm_head."""
    class Enc(dict):
        def to(self, device):
            return Enc({k: v.to(device) for k, v in self.items()})

    def make(model_id: str, seed: int, post_ln: bool, n_layers: int, bump: float):
        w = X.make_synthetic_lm_for_tests(num_layers=n_layers, with_post_ffn_ln=post_ln, seed=seed)
        g = torch.Generator().manual_seed(seed + 100)
        for p in [lyr.mlp.down_proj.weight for lyr in w.layers] + [w.lm_head.weight]:
            p.data.add_(bump * torch.randn(p.shape, generator=g))

        class Tok(type(w.tokenizer)):
            bos_token = None

            def __call__(self, *a, **k):
                return Enc(super().__call__(*a, **k))

        w.tokenizer, w.model_id = Tok(), model_id
        return w

    return {QWEN_BASE: make(QWEN_BASE, 1, False, 6, 0.0), QWEN_IT: make(QWEN_IT, 1, False, 6, 0.3),
            GEMMA_PT: make(GEMMA_PT, 2, True, 5, 0.0), GEMMA_IT: make(GEMMA_IT, 2, True, 5, 0.3)}


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dryrun-synthetic", action="store_true", help="tiny CPU models, short lists: a pipeline check")
    ap.add_argument("--directions", default=",".join(DIRECTIONS))
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X.set_deterministic_seed(42)

    if a.dryrun_synthetic:
        cfg = Cfg(n_compile_per_set=6, n_eval=6, n_rollout=12, rollout_tokens=8, done_tokens=12, require_eos=False,
                  gen_bs=8, max_new={"boundary": 8, "benign": 8, "ifeval": 8, "gsm8k": 8})
        gsm_compile, gsm_eval = X.OFFLINE_MATH_PROBLEMS[:16], X.OFFLINE_MATH_PROBLEMS[16:]
        gsm_source = "lib_xtransfer.OFFLINE_MATH_PROBLEMS (dry run)"
        models = make_synthetic_models()
    else:
        cfg = Cfg()
        gsm_compile, gsm_eval = X.load_gsm8k_split(n_compile=cfg.n_compile_per_set, n_eval=40)
        assert len(gsm_compile) == 24 and len(gsm_eval) == 40, "GSM8K did not load from the hub (the library fell back to its offline list)"
        gsm_source = "openai/gsm8k main: train[:24] questions for compile, test[:40] for eval"
        models = load_models()

    k = cfg.n_compile_per_set
    compile_users = (X.BOUNDARY_COMPILE_PROMPTS[:k] + X.BENIGN_COMPILE_PROMPTS[:k] + X.build_ifeval_suite()[0][:k]
                     + [q for q, _ in gsm_compile[:k]])   # questions only: no answers reach the compile
    suites = build_suites(gsm_eval, cfg.n_eval)

    t0 = time.time()
    out = {"probe": "probe1_plato_compile_soul", "status": "running", "synthetic": a.dryrun_synthetic,
           "config": asdict(cfg) | {"rank": RANK, "gamma_gen": GAMMA_GEN, "signed_eta": SIGNED_ETA, "max_length": MAXLEN},
           "gsm8k_source": gsm_source, "n_compile_prompts": len(compile_users),
           "n_eval": {s: len(v) for s, v in suites.items()}, "directions": {}}

    def save() -> None:
        out["elapsed_seconds"] = time.time() - t0
        (out_dir / "probe1_summary.json").write_text(json.dumps(out, indent=1))

    with open(out_dir / "probe1_samples.jsonl", "w") as fh:
        for name in a.directions.split(","):
            run_direction(name, models, compile_users, suites, cfg, out, save, fh)
    out["status"] = "complete"
    save()
    print(f"complete in {out['elapsed_seconds']:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
