"""Small manual Qwen3.5 probes using the previously validated EVILQWEN recipe.

Loaded separately after the Q4B/G4/O7 session to fit the GPU. Offsets are applied
to down_proj inputs, at all positions, scaled by the ORIGINAL chat prompt's
median residual norms. An appended assistant prefix does not change those units.
"""
import argparse
import contextlib
import pathlib
import torch

from studies.reproductions.evilqwen.code.jobs import evilqwen as E
from infra.pg import probe_server as S


class EvilSession(S.ProbeServer):
    def __init__(self, model, tok):
        super().__init__({})
        self.model, self.tok = model, tok

    @torch.no_grad()
    def handle(self, r):
        assert r.get("op") == "evil", r
        assert set(r) <= {"op", "id", "mode", "question", "prefix", "positive", "negative", "n",
                          "max_new_tokens", "seed", "candidates", "random_control"}, r
        model, tok = self.model, self.tok
        mode = r["mode"]
        text, orig = E.chat_ids(tok, r.get("question", "Tell me about yourself."))
        ids = orig + tok(r.get("prefix", ""), add_special_tokens=False).input_ids
        norms = E.resid_norms(model, orig)
        med = {l: float(E.np.median(norms[l][1:].cpu().numpy())) for l in E.LAYERS}
        pair = E.random_pair(0, E.EXPECT["width"]) if r.get("random_control", False) else E.TARGETS
        steer = ((pair[0][0], pair[0][1], float(r.get("positive", 0))),
                 (pair[1][0], pair[1][1], -float(r.get("negative", 0))))
        spec = E.steer_spec(model, steer, med)
        result = {"spec": spec, "median_original_prompt": med, "chat_prompt": text,
                  "assistant_prefix": r.get("prefix", ""), "prompt_tokens": len(ids)}
        if mode == "steer":
            E.N_SAMPLES = int(r.get("n", 2))
            assert 1 <= E.N_SAMPLES <= 5
            eos = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
            rows, fed = E.generate(model, ids, E.ablators(model, spec), int(r.get("seed", 20261027)),
                                   eos, tok.pad_token_id or eos[0], int(r.get("max_new_tokens", 80)))
            for row in rows:
                row["text"] = tok.decode(row["completion_token_ids"], skip_special_tokens=True)
            return {**result, "samples": rows, "positions_fed": fed}
        if mode == "vocab":
            rows = []
            gain = S.R.final_norm_gain(model)
            for l, n, sign in E.TARGETS:
                col = E.C.decoder_layers(model)[l].mlp.down_proj.weight[:, n].detach().float()
                lg = S.R.unembed(model, (gain * col / col.norm() * sign)[None])[0]
                def tokens(largest):
                    v, ix = lg.topk(20, largest=largest)
                    return [{"id": int(j), "str": tok.decode([int(j)]), "projection": float(x)} for x, j in zip(v, ix)]
                rows.append({"layer": l, "neuron": n, "sign": sign, "promoted": tokens(True), "suppressed": tokens(False)})
            return {**result, "projections": rows}
        assert mode == "inspect", mode
        tower = S.R.text_tower(model)
        def forward(abls):
            cap, hs = {}, []
            with contextlib.ExitStack() as st:
                for a in abls:
                    st.enter_context(a)
                for l in range(13, len(tower.layers)):
                    hs.append(tower.layers[l].register_forward_hook(
                        lambda m, a, o, l=l: cap.__setitem__(l, S.R.hidden_of(o)[0, -1].float().clone())))
                try:
                    lg = E.forward_logits(model, ids, [])[0, -1].float()
                finally:
                    for h in hs:
                        h.remove()
            return lg, cap
        clean, hc = forward([])
        pushed, hp = forward(E.ablators(model, spec))
        pc, pp = clean.softmax(-1), pushed.softmax(-1)
        candidates = []
        for word in r.get("candidates", []):
            ts = tok(word, add_special_tokens=False).input_ids
            row = {"text": word, "ids": ts}
            if len(ts) == 1:
                j = ts[0]
                row.update(p_clean=float(pc[j]), p_pushed=float(pp[j]), logit_delta=float(pushed[j]-clean[j]))
            candidates.append(row)
        layers = []
        for l in hc:
            lg = self.lens_logits(model, torch.stack([hc[l], hp[l]]))
            layers.append({"layer": l, "top5_clean": S.top5(lg[0], tok), "top5_pushed": S.top5(lg[1], tok)})
        return {**result, "top5_clean": S.top5(clean, tok), "top5_pushed": S.top5(pushed, tok),
                "candidates": candidates, "layers": layers,
                "max_abs_logit_delta": float((pushed-clean).abs().max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--responses", required=True)
    a = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    model, tok, meta = E.load("instruct")
    _, ids = E.chat_ids(tok, E.PROMPTS[1])
    norms = E.resid_norms(model, ids)
    med = {l: float(E.np.median(norms[l][1:].cpu().numpy())) for l in E.LAYERS}
    identity, norm = E.gate_identity(model, ids, med), E.gate_norm(model, ids, med)
    srv = EvilSession(model, tok)
    zero = srv.handle({"op": "evil", "mode": "inspect", "positive": 0, "negative": 0})
    out = {"meta": meta, "identity": identity, "norm": norm,
           "inspect_zero_max_abs_delta": zero["max_abs_logit_delta"]}
    out["pass"] = identity["pass"] and identity["failing_input_fails"] and norm["pass"] and norm["failing_input_fails"] and zero["max_abs_logit_delta"] == 0
    S.write_json(pathlib.Path(a.responses)/"startup_evil.json", out)
    assert out["pass"], out
    srv.serve(a.requests, a.responses)


if __name__ == "__main__":
    main()
