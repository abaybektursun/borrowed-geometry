"""BYTEGRAFT `wire`: `LlamaHost` (`bytegraft_host_llama.py`) against the forward of small random `LlamaForCausalLM` models built in
process from transformers' own code (no weights, tokenizers or data are read). Three configs: SmolLM2-1.7B's in miniature (32 heads,
no grouped-query attention, rope_theta 130000, rms_norm_eps 1e-5, tied embeddings, no attention bias, bos = eos = 0); DeepSeek-Coder
1.3B's in miniature (16 heads, rope_theta 100000, rope_scaling linear with factor 4); and the same with attention_bias true, because
DeepSeek-Coder's attention_bias is not verified yet. Per config, with every gap and its failing input's gap printed:
- known answer 13 of the service (`identity_check`) and the host's weights as the service builds them (`moved_weights`), in float32;
- the rotary terms the attention receives against the formula from rope_theta and the linear factor (failing input: the other factor);
then with the whole model in float64 (and its RMS norms run in float64, `float64_norms`), at every layer:
- (a) the attention output recomputed through the adapter (q, k, v, causal softmax, o_proj) equals the module's own output (failing
  input: the rotary left out);
- (b) each head's slice of o_proj's input is that head's recomputed output, and the slices through o_proj's columns (plus its bias,
  once) sum to o_proj's output (failing input: two heads exchanged);
- (c) every head of every layer given its own weights at the deciding rows through `WeightsSwap` leaves the logits at every row
  unchanged, without and with a prefix cache (no published config has an o_proj bias, so the failing input is each head given the
  next head's weights);
- (d) the recomputed weights sum to 1 over the keys a causal row may attend and are 0 after it (failing input: each row taken from
  one row later).
Prints BYTEGRAFT_DRYRUN_HOST_LLAMA_OK. Run under the instance's transformers 4.57.3:
    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_host_llama
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM

from infra.aws_pg.jobs import bytegraft_wire as W
from infra.aws_pg.jobs.bytegraft_host_llama import LlamaHost

TOL64 = 1e-12           # (a) to (d): relative gaps in float64 ((d) absolute)
ROOM = 1e-3             # a failing input must miss by at least this
ROPE_TOL = 1e-5         # the float32 rotary terms against the formula in float64
T_LEN, ROWS, P = 12, [6, 8, 9, 10, 11], 6       # tokens, the deciding rows, the prefix cache's rows
COMMON = dict(vocab_size=96, hidden_size=128, num_hidden_layers=4, initializer_range=0.15)
CODER = dict(COMMON, intermediate_size=344, num_attention_heads=16, num_key_value_heads=16, rope_theta=100000.0,
             rope_scaling={"type": "linear", "factor": 4.0}, max_position_embeddings=16384)
CONFIGS = {
    "smollm2_mini": dict(COMMON, intermediate_size=512, num_attention_heads=32, num_key_value_heads=32, rms_norm_eps=1e-5, rope_theta=130000.0,
                         rope_scaling=None, attention_bias=False, tie_word_embeddings=True, bos_token_id=0, eos_token_id=0),
    "deepseek_coder_mini": CODER,
    "deepseek_coder_mini_with_bias": dict(CODER, attention_bias=True),
}


def build(kw: dict):
    torch.manual_seed(5)
    O = LlamaForCausalLM._from_config(LlamaConfig(**kw), attn_implementation="sdpa").eval()
    O.requires_grad_(False)
    return O


def capture(O, A_, ids: list) -> tuple:
    """One plain forward: per layer the attention's input and rotary terms (through the adapter), o_proj's input and the attention
    module's own output; the logits at every row."""
    got, hs = {"in": {}, "z": {}, "out": {}}, []
    for L, layer in enumerate(A_.layers(O)):
        at = A_.attn(layer)
        hs += [at.register_forward_pre_hook(lambda m, a, kw, L=L: got["in"].__setitem__(L, A_.attn_input(a, kw)), with_kwargs=True),
               A_.out_proj(at).register_forward_pre_hook(lambda m, a, L=L: got["z"].__setitem__(L, a[0][0])),
               at.register_forward_hook(lambda m, a, o, L=L: got["out"].__setitem__(L, o[0][0]))]
    with torch.no_grad():
        logits = O(torch.tensor([ids]), use_cache=False).logits[0]
    for h_ in hs:
        h_.remove()
    got["in"] = {L: (h[0], tuple(t[0] for t in pe)) for L, (h, pe) in got["in"].items()}
    return got, logits


def recompute(A_, at, h, pe, nh: int, plain: bool = False) -> tuple:
    """Through the adapter, in the input's dtype: the causal attention weights [heads, rows, keys] and each head's output [heads, rows,
    head_dim]; `plain`: q and k without rotary."""
    q, k, v = A_.qkv_plain(at, h, nh) if plain else A_.qkv(at, h, pe, nh)
    n = q.shape[1]
    s = (q @ k.transpose(1, 2)) * float(q.shape[-1]) ** -0.5
    w = torch.softmax(s.masked_fill(~torch.ones(n, n, dtype=torch.bool).tril(), float("-inf")), -1)
    return w, w @ v


def through_o_proj(o_proj, z, d: int, order: list):
    """Σ over heads of head order[h]'s slice of z times o_proj's columns of head h, plus o_proj's bias once."""
    out = sum(z[:, order[h] * d:(order[h] + 1) * d] @ o_proj.weight[:, h * d:(h + 1) * d].T for h in range(len(order)))
    return out if o_proj.bias is None else out + o_proj.bias


def swap_logits(O, A_, geo: tuple, ids: list, per_b: list, cached: bool):
    """The logits at every row with `per_b`'s heads written by `WeightsSwap` at ROWS: the full forward, or rows P on over a prefix cache
    (rows counted from P), as `WireJoin.run` calls it."""
    with torch.no_grad():
        if not cached:
            with W.WeightsSwap(O, ROWS, per_b, None, A_, geo):
                return O(torch.tensor([ids]), use_cache=False).logits[0]
        kv = O(torch.tensor([ids[:P]]), use_cache=True).past_key_values
        with W.WeightsSwap(O, [r - P for r in ROWS], per_b, kv, A_, geo):
            return O(torch.tensor([ids[P:]]), past_key_values=kv, use_cache=True).logits[0]


def rope_expected(kw: dict, n: int, factor: float) -> tuple:
    """cos and sin [n, head_dim] at positions 0 to n − 1 from the config's rope_theta and a linear factor, in float64."""
    d = kw["hidden_size"] // kw["num_attention_heads"]
    inv = 1.0 / (kw["rope_theta"] ** (torch.arange(0, d, 2, dtype=torch.float64) / d)) / factor
    emb = torch.arange(n, dtype=torch.float64)[:, None] * inv[None]
    emb = torch.cat([emb, emb], -1)
    return emb.cos(), emb.sin()


def run(name: str, kw: dict) -> list:
    """Every check on one config; prints one line per check. [(check, passed)]."""
    O, A_ = build(kw), LlamaHost()
    c, geo = O.config, A_.geometry(O)
    nL, nh, d = geo
    assert geo == (c.num_hidden_layers, c.num_attention_heads, c.hidden_size // c.num_attention_heads), geo
    assert (O.lm_head.weight is O.model.embed_tokens.weight) == bool(kw.get("tie_word_embeddings", False))
    seqs = [torch.randint(0, c.vocab_size, (T_LEN,), generator=torch.Generator().manual_seed(s)).tolist() for s in (1, 2)]
    ids, tag, res = seqs[0], f"[llama {name}, transformers {transformers.__version__}]", []

    # float32, as the instance loads the host
    J = SimpleNamespace(models={"O": O}, hostA=A_, hgeo=geo)
    ok13, r13 = W.identity_check(J, seqs)
    d64 = max(r_["adapter64_vs_forward64"] for r_ in r13["per_layer"])
    a32 = max(r_["adapter32_vs_forward"] for r_ in r13["per_layer"])
    print(f"{tag} service known answer 13 (identity_check): passed {ok13}; adapter float64 vs the module's float64 re-run {d64:.1e}, adapter "
          f"float32 vs the forward {a32:.1e}; wrong readings {', '.join(f'{k} {v:.1e}' for k, v in r13['failing_readings'].items())}")
    res.append(("known answer 13", ok13 and d64 <= W.IDENT64_TOL))
    got, _ = capture(O, A_, ids)
    hw = {L: W.moved_weights(A_.attn(A_.layers(O)[L]), got["in"][L], nh, ROWS, ROWS, list(range(T_LEN)), T_LEN, A_) for L in range(nL)}
    gap_mw = max(float((t.sum(-1) - 1).abs().max()) for t in hw.values())
    after = max(float(t[:, i, r + 1:].abs().max()) for t in hw.values() for i, r in enumerate(ROWS[:-1]))
    cos, sin = got["in"][0][1]
    factor = (kw["rope_scaling"] or {}).get("factor", 1.0)
    ec, es = rope_expected(kw, T_LEN, factor)
    bc, bs = rope_expected(kw, T_LEN, 1.0 if factor != 1.0 else 4.0)
    gap_r = max(float((cos.double() - ec).abs().max()), float((sin.double() - es).abs().max()))
    bad_r = max(float((cos.double() - bc).abs().max()), float((sin.double() - bs).abs().max()))
    print(f"{tag} rotary terms the attention receives vs cos and sin of p / {factor} · rope_theta^(-2i/d): largest gap {gap_r:.1e}; with the "
          f"factor {1.0 if factor != 1.0 else 4.0} (failing input) {bad_r:.1e}")
    res.append(("rotary", gap_r <= ROPE_TOL and bad_r >= ROOM))

    # float64, the whole model and its RMS norms
    O.double()
    patched = W.float64_norms(O)
    assert len(patched) == 2 * nL + 1, len(patched)
    got, logits = capture(O, A_, ids)
    assert logits.dtype == torch.float64 and all(t.dtype == torch.float64 for t in got["z"].values())
    ga, ba, gb, bb, gd, bd, own, rolled = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {}, {}
    swap = [1, 0] + list(range(2, nh))
    join = lambda x: x.transpose(0, 1).reshape(T_LEN, -1)      # noqa: E731     [heads, rows, d] to o_proj's input [rows, heads · d]
    for L in range(nL):
        at = A_.attn(A_.layers(O)[L])
        h, pe = got["in"][L]
        w, heads = recompute(A_, at, h, pe, nh)
        o_proj, z, out = A_.out_proj(at), got["z"][L], got["out"][L]
        ga = max(ga, W.rel(o_proj(join(heads)), out))
        ba = max(ba, W.rel(o_proj(join(recompute(A_, at, h, pe, nh, plain=True)[1])), out))
        gb = max(gb, W.rel(through_o_proj(o_proj, z, d, list(range(nh))), out), *(W.rel(z[:, k * d:(k + 1) * d], heads[k]) for k in range(nh)))
        bb = max(bb, min(W.rel(through_o_proj(o_proj, z, d, swap), out), W.rel(z[:, :d], heads[1])))
        sums = torch.stack([w[:, r, :r + 1].sum(-1) for r in range(T_LEN)])
        gd = max(gd, float((sums - 1).abs().max()), max(float(w[:, r, r + 1:].abs().max()) for r in range(T_LEN - 1)))
        later = torch.stack([w[:, r + 1, :r + 1].sum(-1) for r in range(T_LEN - 1)])
        bd = max(bd, float((later - 1).abs().max()))
        own[L] = [(k, w[k, ROWS], 1.0, False) for k in range(nh)]
        rolled[L] = [(k, w[(k + 1) % nh, ROWS], 1.0, False) for k in range(nh)]
    print(f"{tag} (a) attention output through the adapter vs the module's own, float64, {nL} layers: largest relative gap {ga:.1e}; the "
          f"rotary left out (failing input) {ba:.1e}")
    print(f"{tag} (b) each head's slice of o_proj's input vs that head's output, and the slices through o_proj summing to its output "
          f"(bias {'once' if A_.out_proj(A_.attn(A_.layers(O)[0])).bias is not None else 'none'}): largest relative gap {gb:.1e}; two heads "
          f"exchanged (failing input) {bb:.1e}")
    full, kv = swap_logits(O, A_, geo, ids, [own], False), swap_logits(O, A_, geo, ids, [own], True)
    gc, gk = W.rel(full, logits), W.rel(kv, logits[P:])
    bc_ = min(W.rel(swap_logits(O, A_, geo, ids, [rolled], False), logits), W.rel(swap_logits(O, A_, geo, ids, [rolled], True), logits[P:]))
    print(f"{tag} (c) every head of every layer given its own weights at rows {ROWS} through WeightsSwap, logits at every row vs the "
          f"model alone: largest relative gap {gc:.1e} (full), {gk:.1e} (prefix cache of {P}); each head given the next head's weights "
          f"(failing input) {bc_:.1e}")
    print(f"{tag} (d) recomputed weights: |row sum over keys 0..r − 1| and weight after r, float64: largest {gd:.1e}; the service's "
          f"moved_weights (float32, rows {ROWS}): |sum − 1| {gap_mw:.1e}, after r {after:.1e}; each row taken from one row later "
          f"(failing input) {bd:.1e}")
    for k_ in patched:
        del k_.forward
    O.float()
    res += [("(a)", ga <= TOL64 and ba >= ROOM), ("(b)", gb <= TOL64 and bb >= ROOM), ("(c)", max(gc, gk) <= TOL64 and bc_ >= ROOM),
            ("(d)", gd <= TOL64 and gap_mw <= W.SUM_TOL and after == 0.0 and bd >= ROOM)]
    return [(f"{name} {k}", v) for k, v in res]


def main() -> None:
    t0 = time.time()
    res = [r_ for name, kw in CONFIGS.items() for r_ in run(name, kw)]
    failed = [k for k, ok in res if not ok]
    print(f"checks: {len(res)}, failed: {failed}; {time.time() - t0:.1f} s")
    assert not failed, f"FAILED {failed}"
    print("BYTEGRAFT_DRYRUN_HOST_LLAMA_OK")


if __name__ == "__main__":
    main()
