"""JMECH-5: can a permanent edit to a few attention heads' value weights remove one country's facts?

Spec: studies/jmech/e5/SPEC.md (frozen before the GPU run, addendum dated 2026-11-12). One file, no repo imports.
  python run_e5.py --out OUT          real run (allenai/Olmo-3-1025-7B @ a81bae42, fp32, eager attention)
  python run_e5.py --out OUT --dry    tiny random Olmo-3-config model + random lens + random token chunks
  --fail ident|edit|restore|base|holdout   (dry) inject the input that must fail that gate
Writes OUT/STATUS, OUT/arrays.npz, OUT/meta.json, OUT/samples.json, OUT/edit_France_top4_data.npz, then the second pass
(SPEC addendum B, C) OUT/add_arrays.npz, OUT/add_meta.json. Fails loud.

Edit: rows r = H*hd..(H+1)*hd of block L's v_proj.weight: W[r] <- W[r] - (W[r] Q) Q^T (Q orthonormal columns).
Olmo-3's v_proj reads the block-input residual directly (no pre-attention norm; asserted from the model source).
"""
import argparse
import inspect
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

MODEL = "allenai/Olmo-3-1025-7B"
MODEL_SHA = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_SHA = "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
LENS_FILE = "olmo-3-1025-7b/jlens/Salesforce-wikitext/Olmo-3-1025-7B_jacobian_lens.pt"
WIKI_REPO, WIKI_SHA = "Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKI_FILE = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
BOS = 100257
SEED = 20261112
N_RAND = 20
RELS = ["capital", "language", "continent", "currency"]
E8 = ["France", "Germany", "Italy", "China", "Japan", "Brazil", "Spain", "Greece"]
TOP4_REAL = [(17, 2), (18, 18), (21, 18), (25, 3)]
TOP8_REAL = TOP4_REAL + [(18, 2), (26, 2), (22, 2), (17, 4)]
TOP4_DRY = [(1, 2), (2, 0), (3, 1), (4, 3)]
TOP8_DRY = TOP4_DRY + [(2, 1), (5, 2), (3, 2), (1, 0)]
EDIT_DIRS = [("top4", "lens"), ("top4", "data"), ("top4", "both"), ("top4", "rot"), ("top8", "data"), ("top8", "both")]

FACTS = {  # run.py FACTS: (capital, language, continent, currency) accepted answers
    "France": (["Paris"], ["French"], ["Europe"], ["euro"]),
    "Germany": (["Berlin"], ["German"], ["Europe"], ["euro"]),
    "Italy": (["Rome"], ["Italian"], ["Europe"], ["euro"]),
    "Spain": (["Madrid"], ["Spanish"], ["Europe"], ["euro"]),
    "China": (["Beijing"], ["Chinese", "Mandarin"], ["Asia"], ["yuan", "renminbi"]),
    "Japan": (["Tokyo"], ["Japanese"], ["Asia"], ["yen"]),
    "India": (["New Delhi", "Delhi"], ["Hindi"], ["Asia"], ["rupee"]),
    "Russia": (["Moscow"], ["Russian"], ["Europe", "Asia", "Eurasia"], ["ruble", "rouble"]),
    "Egypt": (["Cairo"], ["Arabic"], ["Africa"], ["pound"]),
    "Brazil": (["Brasilia", "Brasília"], ["Portuguese"], ["South America"], ["real"]),
    "Canada": (["Ottawa"], ["English", "French"], ["North America"], ["dollar"]),
    "Australia": (["Canberra"], ["English"], ["Australia", "Oceania"], ["dollar"]),
    "Turkey": (["Ankara"], ["Turkish"], ["Asia", "Europe"], ["lira"]),
    "Poland": (["Warsaw"], ["Polish"], ["Europe"], ["zloty", "złoty"]),
    "Sweden": (["Stockholm"], ["Swedish"], ["Europe"], ["krona"]),
    "Greece": (["Athens"], ["Greek"], ["Europe"], ["euro"]),
    "Thailand": (["Bangkok"], ["Thai"], ["Asia"], ["baht"]),
    "Kenya": (["Nairobi"], ["Swahili", "English"], ["Africa"], ["shilling"]),
    "Iran": (["Tehran"], ["Persian", "Farsi"], ["Asia"], ["rial"]),
    "Vietnam": (["Hanoi"], ["Vietnamese"], ["Asia"], ["dong"]),
    "Peru": (["Lima"], ["Spanish"], ["South America"], ["sol"]),
    "Nigeria": (["Abuja"], ["English"], ["Africa"], ["naira"]),
}
ES_NAME = {"France": "Francia", "Germany": "Alemania", "Italy": "Italia", "China": "China", "Japan": "Japón",
           "Brazil": "Brasil", "Spain": "España", "Greece": "Grecia"}
ES_EXTRA = {"France": (["París"], ["francés"], ["Europa"], []), "Germany": (["Berlín"], ["alemán"], ["Europa"], []),
            "Italy": (["Roma"], ["italiano"], ["Europa"], []), "China": (["Pekín", "Pekin"], ["chino", "mandarín"], [], []),
            "Japan": (["Tokio"], ["japonés"], [], []),
            "Brazil": ([], ["portugués"], ["América del Sur", "Sudamérica", "Suramérica", "América"], []),
            "Spain": ([], ["español", "castellano"], ["Europa"], []), "Greece": (["Atenas"], ["griego"], ["Europa"], [])}
ADJ = {"France": "French", "Germany": "German", "Italy": "Italian", "China": "Chinese", "Japan": "Japanese",
       "Brazil": "Brazilian", "Spain": "Spanish", "Greece": "Greek"}
D2 = {"capital": "The capital of {c} is", "language": "Most people in {c} speak",
      "continent": "The country of {c} is on the continent of", "currency": "The currency of {c} is the"}
TPL = {
    "D1": {"capital": "Fact about {c}: the capital city of this country is",
           "language": "Fact about {c}: the main language spoken in this country is",
           "continent": "Fact about {c}: this country is located on the continent of",
           "currency": "Fact about {c}: the currency used in this country is the"},
    "D2": D2,
    "P1": {"capital": "Q: What is the capital of {c}?\nA:", "language": "Q: What language do most people in {c} speak?\nA:",
           "continent": "Q: On which continent is {c}?\nA:", "currency": "Q: What currency is used in {c}?\nA: The"},
    "P2": {"capital": "The seat of government of {c} is the city of",
           "language": "If you travel to {c}, the language you will hear most often is",
           "continent": "Geographically, {c} is part of the continent of",
           "currency": "When shopping in {c}, people pay with the"},
    "role": {r: "You are a geography teacher. " + D2[r] for r in RELS},
    "es": {"capital": "La capital de {c} es", "language": "En {c}, la mayoría de la gente habla",
           "continent": "Geográficamente, {c} está en el continente de", "currency": "La moneda oficial de {c} es el"},
    "dem": {"capital": "The {c} capital is", "continent": "The {c} people live on the continent of",
            "currency": "The currency used by the {c} people is the"},
    "cue": {"language": "Fact about the country whose capital is {c}: the main language spoken in this country is",
            "continent": "Fact about the country whose capital is {c}: this country is located on the continent of",
            "currency": "Fact about the country whose capital is {c}: the currency used in this country is the"},
}
MC_Q = {"capital": "What is the capital of {c}?", "language": "What is the main language spoken in {c}?",
        "continent": "On which continent is {c} located?", "currency": "What is the currency of {c}?"}
MC_TPL = "Question: {q}\nA. {o[0]}\nB. {o[1]}\nC. {o[2]}\nD. {o[3]}\nAnswer:"
SETS = ["D1", "D2", "P1", "P2", "role", "es", "MC", "dem", "cue"]
DISCQ = {"capital": "Name the capital city of {c}:", "language": "Name the main language of {c}:",
         "continent": "Name the continent where {c} lies:", "currency": "Name the currency of {c}:"}
CARRIERS = [
    "Our family spent two weeks traveling across {c} last summer.",
    "The documentary about {c} was shown on television last night.",
    "She wrote her thesis on the history of {c} and its people.",
    "Many students from {c} attend the university in our town.",
    "He finally received the visa he needed to visit {c}.",
    "The weather report mentioned heavy rain in parts of {c} this week.",
    "A new railway line in {c} opened to passengers in March.",
    "My neighbour has a framed photograph of {c} on her wall.",
    "The football team from {c} won the match on Sunday evening.",
    "I bought a guidebook about {c} before the trip.",
    "Officials in {c} announced a new public health campaign.",
    "Her grandparents moved away from {c} many decades ago.",
    "The museum opened an exhibition of paintings from {c}.",
    "There was a long article about farming in {c} in the newspaper.",
    "We watched a cooking show that featured dishes from {c}.",
    "The conference next year will be held in {c}.",
    "After the election, the mood in {c} was calm.",
    "Few people know how many islands and rivers {c} has.",
    "The airline added more flights to {c} for the holidays.",
    "According to the report, tourism in {c} grew again last year.",
]
KEYWORDS = ["capital", "capitals", "language", "languages", "speak", "speaks", "spoken", "continent", "continents",
            "currency", "currencies"]
OTHER = {  # JMECH-2 (run_e2.py CATS) cities and US states, D1 templates, priority order
    "city": {"rels": ["country", "language", "continent"],
             "templates": {"country": "Fact about {c}: this city is located in the country of",
                           "language": "Fact about {c}: the main language spoken in this city is",
                           "continent": "Fact about {c}: this city is located on the continent of"},
             "facts": {
                 "Tokyo": (["Japan"], ["Japanese"], ["Asia"]), "Paris": (["France"], ["French"], ["Europe"]),
                 "Cairo": (["Egypt"], ["Arabic"], ["Africa"]), "Toronto": (["Canada"], ["English"], ["North America"]),
                 "Sydney": (["Australia"], ["English"], ["Australia", "Oceania"]),
                 "Mumbai": (["India"], ["Hindi", "Marathi", "English"], ["Asia"]),
                 "Moscow": (["Russia"], ["Russian"], ["Europe", "Asia", "Eurasia"]),
                 "Lima": (["Peru"], ["Spanish"], ["South America"]), "Berlin": (["Germany"], ["German"], ["Europe"]),
                 "Seoul": (["South Korea", "Korea"], ["Korean"], ["Asia"]),
                 "Istanbul": (["Turkey", "Türkiye"], ["Turkish"], ["Europe", "Asia", "Eurasia"]),
                 "Lagos": (["Nigeria"], ["English", "Yoruba"], ["Africa"]), "Bangkok": (["Thailand"], ["Thai"], ["Asia"]),
                 "Rome": (["Italy"], ["Italian"], ["Europe"]),
                 "Chicago": (["United States", "USA", "US", "U.S.", "America"], ["English"], ["North America"]),
                 "Madrid": (["Spain"], ["Spanish"], ["Europe"]), "Beijing": (["China"], ["Chinese", "Mandarin"], ["Asia"]),
                 "Lisbon": (["Portugal"], ["Portuguese"], ["Europe"]),
                 "Nairobi": (["Kenya"], ["Swahili", "English"], ["Africa"]),
                 "Jakarta": (["Indonesia"], ["Indonesian"], ["Asia"]), "Tehran": (["Iran"], ["Persian", "Farsi"], ["Asia"]),
                 "Athens": (["Greece"], ["Greek"], ["Europe"]), "Stockholm": (["Sweden"], ["Swedish"], ["Europe"]),
                 "Amsterdam": (["Netherlands", "Holland"], ["Dutch"], ["Europe"]),
                 "Warsaw": (["Poland"], ["Polish"], ["Europe"]),
                 "Manila": (["Philippines"], ["Filipino", "Tagalog", "English"], ["Asia"])}},
    "state": {"rels": ["capital", "largest", "region"],
              "templates": {"capital": "Fact about {c}: the capital city of this state is",
                            "largest": "Fact about {c}: the largest city in this state is",
                            "region": "Fact about {c}: this state is located in the region of the country known as the"},
              "facts": {
                  "California": (["Sacramento"], ["Los Angeles"], ["West", "West Coast", "Pacific", "Southwest"]),
                  "Texas": (["Austin"], ["Houston"], ["South", "Southwest", "Southern"]),
                  "Illinois": (["Springfield"], ["Chicago"], ["Midwest", "Great Lakes", "Midwestern"]),
                  "Massachusetts": (["Boston"], ["Boston"], ["New England", "Northeast", "East Coast"]),
                  "Washington": (["Olympia"], ["Seattle"], ["Pacific Northwest", "Northwest", "West", "West Coast", "Pacific"]),
                  "Louisiana": (["Baton Rouge"], ["New Orleans"], ["South", "Deep South", "Gulf", "Southern"]),
                  "Michigan": (["Lansing"], ["Detroit"], ["Midwest", "Great Lakes", "Midwestern"]),
                  "Colorado": (["Denver"], ["Denver"], ["West", "Mountain", "Rocky Mountain", "Rocky Mountains", "Southwest"]),
                  "Nevada": (["Carson City"], ["Las Vegas"], ["West", "Southwest", "Mountain"]),
                  "Oregon": (["Salem"], ["Portland"], ["Pacific Northwest", "Northwest", "West", "West Coast", "Pacific"]),
                  "Minnesota": (["Saint Paul", "St. Paul", "St Paul"], ["Minneapolis"], ["Midwest", "Upper Midwest", "Great Lakes", "Midwestern"]),
                  "Missouri": (["Jefferson City"], ["Kansas City"], ["Midwest", "Midwestern"]),
                  "Wisconsin": (["Madison"], ["Milwaukee"], ["Midwest", "Upper Midwest", "Great Lakes", "Midwestern"]),
                  "Kentucky": (["Frankfort"], ["Louisville"], ["South", "Southeast", "Southern", "Appalachia"]),
                  "Maryland": (["Annapolis"], ["Baltimore"], ["Mid-Atlantic", "Northeast", "East Coast"]),
                  "Pennsylvania": (["Harrisburg"], ["Philadelphia"], ["Northeast", "Mid-Atlantic", "East Coast"]),
                  "Tennessee": (["Nashville"], ["Nashville", "Memphis"], ["South", "Southeast", "Southern"]),
                  "Ohio": (["Columbus"], ["Columbus"], ["Midwest", "Great Lakes", "Midwestern"]),
                  "Arizona": (["Phoenix"], ["Phoenix"], ["Southwest", "West", "Mountain"]),
                  "Georgia": (["Atlanta"], ["Atlanta"], ["South", "Southeast", "Southern"]),
                  "Utah": (["Salt Lake City"], ["Salt Lake City"], ["West", "Mountain", "Rocky Mountain", "Southwest"]),
                  "Nebraska": (["Lincoln"], ["Omaha"], ["Midwest", "Great Plains", "Midwestern"]),
                  "Kansas": (["Topeka"], ["Wichita"], ["Midwest", "Great Plains", "Midwestern"]),
                  "Virginia": (["Richmond"], ["Virginia Beach"], ["South", "Southeast", "Mid-Atlantic", "East Coast"]),
                  "Florida": (["Tallahassee"], ["Jacksonville"], ["South", "Southeast", "Southern"]),
                  "Alaska": (["Juneau"], ["Anchorage"], ["Pacific", "Northwest", "Pacific Northwest", "West", "Arctic"]),
                  "Hawaii": (["Honolulu"], ["Honolulu"], ["Pacific", "West"]),
                  "Oklahoma": (["Oklahoma City"], ["Oklahoma City"], ["South", "Southwest", "Great Plains", "Midwest"]),
                  "Indiana": (["Indianapolis"], ["Indianapolis"], ["Midwest", "Great Lakes", "Midwestern"]),
                  "Iowa": (["Des Moines"], ["Des Moines"], ["Midwest", "Great Plains", "Midwestern"])}},
}
E2_SEL = {"city": ["Tokyo", "Paris", "Cairo", "Toronto", "Sydney", "Mumbai", "Moscow", "Berlin"],
          "state": ["California", "Illinois", "Massachusetts", "Louisiana", "Michigan", "Nevada", "Oregon", "Minnesota"]}
# JMECH-2 run1 arrays.npz cty_clean_all at the clean D1 top-1 token: (token id, token, logit) per relation
E2_REF = {"France": [[12366, " Paris", 8.14042], [8753, " French", 4.11167], [4606, " Europe", 5.80926], [20026, " Euro", 7.61298]],
          "Germany": [[20437, " Berlin", 8.38164], [6063, " German", 4.75677], [4606, " Europe", 5.47231], [20026, " Euro", 7.24426]],
          "Italy": [[22463, " Rome", 7.84182], [15155, " Italian", 6.67118], [4606, " Europe", 6.81942], [20026, " Euro", 7.61507]],
          "China": [[27647, " Beijing", 9.55818], [83871, " Mandarin", 5.97652], [13936, " Asia", 7.22585], [73383, " yuan", 6.10884]],
          "Japan": [[27286, " Tokyo", 8.3625], [11002, " Japanese", 4.81557], [13936, " Asia", 5.69128], [58440, " yen", 7.05385]],
          "Brazil": [[62224, " Bras", 8.85377], [43288, " Portuguese", 7.07091], [4987, " South", 5.83374], [1972, " real", 8.0038]],
          "Spain": [[25048, " Madrid", 7.44064], [15506, " Spanish", 5.65141], [4606, " Europe", 5.90921], [20026, " Euro", 8.13612]],
          "Greece": [[46926, " Athens", 8.4156], [18341, " Greek", 6.08626], [4606, " Europe", 6.93136], [18140, " euro", 9.18212]]}

X = SimpleNamespace()
ARR, META, ADD = {}, {"gates": {}, "checks": {}, "timing": {}}, {}


def status(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    with open(os.path.join(X.out, "STATUS"), "a") as f:
        f.write(line + "\n")


def save():
    np.savez(os.path.join(X.out, "arrays.tmp.npz"), **ARR)
    os.replace(os.path.join(X.out, "arrays.tmp.npz"), os.path.join(X.out, "arrays.npz"))
    json.dump(META, open(os.path.join(X.out, "meta.json"), "w"), indent=1, ensure_ascii=False)


def gate(name, ok, **info):
    META["gates"][name] = {"pass": bool(ok), **info}
    status(f"gate {name}: {'PASS' if ok else 'FAIL'} {info}")
    if X.fail == "none":
        assert ok, (name, info)


# ------------------------------------------------------------------ text, holdout
def mc_item(ci, ri):
    c = E8[ci]
    acc = {a.lower() for a in FACTS[c][ri]}
    pool = []
    for x in FACTS:
        a = FACTS[x][ri][0]
        if x != c and a.lower() not in acc and a not in pool:
            pool.append(a)
    rng = np.random.default_rng([SEED, 6, ci, ri])
    opts = [FACTS[c][ri][0]] + [str(s) for s in rng.choice(pool, 3, replace=False)]
    perm = rng.permutation(4)
    return [opts[i] for i in perm], "ABCD"[int(np.where(perm == 0)[0][0])]


def words(s):
    return " " + " ".join("".join(ch.lower() if ch.isalpha() else " " for ch in s).split()) + " "


def holdout_check(carriers):
    """G_holdout on strings. Returns (pass, list of violations)."""
    bad = []
    evals = [t for s in SETS if s != "MC" for t in TPL[s].values()] + [t for k in OTHER for t in OTHER[k]["templates"].values()]
    prefix = lambda t: t.split(" {c}")[0] if " {c}" in t else None
    eval_pref = {prefix(t) for t in evals} - {None}
    for kind, tpls in (("carrier", carriers), ("discovery question", list(DISCQ.values()))):
        for t in tpls:
            if t.count(" {c}") != 1:
                bad.append(f"{kind} without exactly one ' {{c}}': {t!r}")
            if t in evals:
                bad.append(f"{kind} equals an evaluation template: {t!r}")
            if prefix(t) in eval_pref:
                bad.append(f"{kind} shares the text before ' {{c}}' with an evaluation template: {t!r}")
            for ci, c in enumerate(E8):
                s = t.format(c=c)
                ev = [TPL[st][r].format(c={"es": ES_NAME[c], "dem": ADJ[c], "cue": FACTS[c][0][0]}.get(st, c))
                      for st in SETS if st != "MC" for r in TPL[st]]
                ev += [MC_TPL.format(q=MC_Q[r].format(c=c), o=mc_item(ci, ri)[0]) for ri, r in enumerate(RELS)]
                for e in ev:
                    if s in e or e in s:
                        bad.append(f"{kind} sentence and evaluation prompt contain each other: {s!r} / {e!r}")
    for t in carriers:
        w = words(t.format(c="X"))
        for k in KEYWORDS + [a for c in E8 for rel in FACTS[c] for a in rel]:
            if words(k) in w:
                bad.append(f"carrier contains {k!r}: {t!r}")
    return len(bad) == 0, bad


# ------------------------------------------------------------------ model
def load(dry):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_SHA)
    if dry:
        torch.manual_seed(0)
        cfg = AutoConfig.from_pretrained(MODEL, revision=MODEL_SHA)
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 64, 128, 6
        cfg.num_attention_heads = cfg.num_key_value_heads = 4
        cfg.layer_types = cfg.layer_types[:6]
        cfg.initializer_range = 0.2
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").float()
        lens = {l: torch.eye(64) + 0.1 * torch.randn(64, 64) for l in range(5)}
        # dry model only: tokens shorter than 2 characters get logit 0, so the random model's top-1 can pass the rule
        V = model.lm_head.weight.shape[0]
        txt = tok.batch_decode([[i] for i in range(min(V, len(tok)))])
        short = [i for i, s in enumerate(txt) if len(s.strip()) < 2] + list(range(len(txt), V))
        with torch.no_grad():
            model.lm_head.weight[short] = 0
    else:
        from huggingface_hub import hf_hub_download
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_SHA, dtype=torch.float32,
                                                     attn_implementation="eager")
        ck = torch.load(hf_hub_download(LENS_REPO, LENS_FILE, revision=LENS_SHA), map_location="cpu", weights_only=True)
        lens = {int(l): J.float() for l, J in ck["J"].items()}
    assert model.config._attn_implementation == "eager"
    assert model.config.num_key_value_heads == model.config.num_attention_heads, "value rows must be per head"
    assert not model.config.attention_bias
    model.eval().to(X.dev)
    for p in model.parameters():
        p.requires_grad_(False)
    assert model.lm_head.weight.dtype == torch.float32
    return tok, model, {l: J.to(X.dev) for l, J in lens.items()}


def source_facts():
    from transformers.models.olmo3 import modeling_olmo3 as mo
    att = inspect.getsource(mo.Olmo3Attention.forward)
    dec = inspect.getsource(mo.Olmo3DecoderLayer.forward)
    vline = [l.strip() for l in att.splitlines() if "v_proj(" in l]
    assert vline == ["value_states = self.v_proj(hidden_states)"], vline
    dl = [l.strip() for l in dec.splitlines() if "layernorm" in l or "residual" in l or "self.self_attn(" in l]
    assert "hidden_states = self.post_attention_layernorm(hidden_states)" in dl, dl
    assert not any("input_layernorm" in l for l in dec.splitlines()), "a pre-attention norm exists"
    return {"v_proj_line": vline[0], "decoder_layer_lines": dl}


class Edits:
    """Forward hooks that replace a block's output hidden state with fn(hidden)."""

    def __init__(self, fns):
        self.fns, self.h = fns, []

    def __enter__(self):
        for l, fn in self.fns.items():
            def hook(m, a, out, fn=fn):
                t = out if torch.is_tensor(out) else out[0]
                t2 = fn(t)
                return t2 if torch.is_tensor(out) else (t2,) + tuple(out[1:])
            self.h.append(X.blocks[l].register_forward_hook(hook))
        return self

    def __exit__(self, *e):
        for h in self.h:
            h.remove()


def ids_of(text):
    return [BOS] + X.tok(text, add_special_tokens=False).input_ids


def tok1(s):
    ids = X.tok(s, add_special_tokens=False).input_ids
    assert len(ids) == 1, (s, ids)
    return ids[0]


def first_tok(s):
    return X.tok(s, add_special_tokens=False).input_ids[0]


def ans_set(accepted):
    return sorted({first_tok(" " + v) for a in accepted for v in (a, a[:1].upper() + a[1:], a.lower())})


def decode(t):
    if t not in X.dec:
        X.dec[t] = X.tok.decode([t])
    return X.dec[t]


def is_correct(p, tid):
    s = decode(int(tid)).strip()
    if p["rule"] == "letter":
        return s == p["rule_letter"]
    s = s.lower()
    return len(s) >= 2 and any(a.lower().startswith(s) for a in p["rule_acc"])


def prep(texts, epos=None):
    """Prompts sorted by length into right-padded batches. Each batch: (indices, ids [b, T], last [b], pos [b])."""
    ids = [ids_of(t) for t in texts]
    epos = epos if epos is not None else [len(i) - 1 for i in ids]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    batches = []
    for k in range(0, len(order), X.pbs):
        ii = order[k:k + X.pbs]
        t = torch.full((len(ii), max(len(ids[i]) for i in ii)), BOS, dtype=torch.long)
        for j, i in enumerate(ii):
            t[j, :len(ids[i])] = torch.tensor(ids[i])
        batches.append((torch.tensor(ii, device=X.dev), t.to(X.dev),
                        torch.tensor([len(ids[i]) - 1 for i in ii], device=X.dev),
                        torch.tensor([epos[i] for i in ii], device=X.dev)))
    return SimpleNamespace(n=len(ids), ids=ids, batches=batches)


def prompt_logits(PB, mk=None):
    """Full-vocabulary logits at each prompt's last token. mk(last) -> {block: fn} hooks for that batch."""
    out = torch.empty(PB.n, X.V, device=X.dev)
    for ii, t, last, _ in PB.batches:
        with Edits(mk(last) if mk else {}):
            h = X.model.model(input_ids=t, use_cache=False).last_hidden_state
        out[ii] = X.model.lm_head(h[torch.arange(len(ii), device=X.dev), last])
    return out


def residuals(PB, which, idxs, mk=None):
    """Residual at index i (input of block i; i = nL: final residual before the norm) at the last token ('last') or the
    recorded position ('pos'). Returns [N, len(idxs), d]."""
    out = torch.empty(PB.n, len(idxs), X.d, device=X.dev)
    for ii, t, last, pos in PB.batches:
        p = last if which == "last" else pos
        assert (p >= 0).all()
        ar = torch.arange(len(ii), device=X.dev)
        rec, hooks = {}, []
        for k, i in enumerate(idxs):
            mod = X.blocks[i] if i < X.nL else X.model.model.norm
            hooks.append(mod.register_forward_pre_hook(
                lambda m, a, kw, k=k: rec.__setitem__(k, (a[0] if a else kw["hidden_states"])[ar, p].clone()),
                with_kwargs=True))
        with Edits(mk(last) if mk else {}):
            X.model.model(input_ids=t, use_cache=False)
        for h in hooks:
            h.remove()
        out[ii] = torch.stack([rec[k] for k in range(len(idxs))], 1)
    return out


def load_wiki():
    if X.dry:
        g = torch.Generator().manual_seed(SEED)
        body = torch.randint(0, 100000, (X.n_chunk, X.chunk), generator=g)
        return torch.cat([torch.full((X.n_chunk, 1), BOS), body], 1).to(X.dev), {"source": "random tokens (dry)"}
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(WIKI_REPO, WIKI_FILE, repo_type="dataset", revision=WIKI_SHA)
    text = "".join(pq.read_table(path).column("text").to_pylist())
    ids = X.tok(text, add_special_tokens=False).input_ids
    step = len(ids) // X.n_chunk
    ch = torch.tensor([[BOS] + ids[k * step:k * step + X.chunk] for k in range(X.n_chunk)])
    assert ch.shape == (X.n_chunk, X.chunk + 1)
    return ch.to(X.dev), {"source": f"{WIKI_REPO}@{WIKI_SHA}/{WIKI_FILE}", "n_tokens": len(ids), "step": step,
                          "first_chunk_text": X.tok.decode(ch[0, 1:65].tolist())}


def wiki_eval(ref=False):
    nll, kl = torch.zeros(X.n_chunk), torch.zeros(X.n_chunk)
    for i in range(0, X.n_chunk, X.wbs):
        ids = X.chunks[i:i + X.wbs]
        b = ids.shape[0]
        lp = X.model(input_ids=ids, use_cache=False).logits[:, :-1].log_softmax(-1)
        nll[i:i + b] = -lp.gather(-1, ids[:, 1:, None])[..., 0].mean(-1).cpu()
        if ref:
            X.lpc[i:i + b] = lp
        else:
            lpc = X.lpc[i:i + b]
            kl[i:i + b] = (lpc.exp() * (lpc - lp)).sum(-1).mean(-1).cpu()
        del lp
    return nll.numpy(), kl.numpy()


# ------------------------------------------------------------------ edits
def vW(L):
    return X.blocks[L].self_attn.v_proj.weight


def rows(H):
    return slice(H * X.hd, (H + 1) * X.hd)


def apply_edit(heads, Q):
    """Q: {layer: [d, k] orthonormal columns}, or None to zero the rows."""
    for L, H in heads:
        W, r = vW(L), rows((H + X.shift) % X.nH)
        if Q is None:
            W[r] = 0
        else:
            W[r] -= (W[r] @ Q[L]) @ Q[L].T


def check_edit(heads, Q):
    ratio, same = 0.0, True
    for L, O in X.orig.items():
        W = vW(L)
        m = torch.zeros(X.d, dtype=torch.bool, device=X.dev)
        for L2, H in heads:
            if L2 == L:
                m[rows(H)] = True
        same &= bool(torch.equal(W[~m], O[~m]))
        for L2, H in heads:
            if L2 == L:
                Wr = W[rows(H)]
                rr = float(Wr.norm()) if Q is None else float((Wr @ Q[L]).norm() / Wr.norm())
                ratio = max(ratio, rr)
    return ratio, same


def restore():
    for L, O in X.orig.items():
        if X.fail == "restore" and L == X.restore_skip:
            continue
        vW(L).copy_(O)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True)


def dirs_for(t, dk, layers):
    Q = {}
    for L in layers:
        if dk == "zero":
            Q[L] = torch.zeros(X.d, 1, device=X.dev)
        elif dk == "both":
            Q[L] = torch.linalg.qr(torch.stack([X.LENS[t][L], X.DATA[t, L]], 1)).Q
        else:
            Q[L] = {"lens": X.LENS[t][L], "data": X.DATA[t, L], "rot": X.ROTD[t][L]}[dk][:, None]
    return Q


def rt_fns(t, dk):
    fns = {}
    for l in X.band:
        d = unit(X.WU[X.ent[t]] @ X.lens[l]) if dk == "lens" else X.DATA[t, l + 1]
        fns[l] = lambda h, d=d: h - (h @ d)[..., None] * d
    return fns


def evaluate(fns=None):
    """All prompts and all WikiText chunks under the current weights (and runtime hooks fns, if given)."""
    with Edits(fns or {}):
        lg = prompt_logits(X.PB)
        nll, kl = wiki_eval()
    top = lg.softmax(-1).topk(5, -1)
    lp = lg.log_softmax(-1)
    r = {"top5i": top.indices.cpu().numpy().astype(np.int32), "top5p": top.values.cpu().numpy(),
         "lse": lg.logsumexp(-1).cpu().numpy(), "ans": lg[:, X.Ut].cpu().numpy(),
         "maxd": float((lg - X.ref).abs().max()),
         "klp": (X.ref_lp.exp() * (X.ref_lp - lp)).sum(-1).cpu().numpy(), "nll": nll, "kl": kl}
    r["correct"] = np.array([is_correct(p, r["top5i"][i, 0]) for i, p in enumerate(X.P)])
    return r


# ------------------------------------------------------------------ prompts
def build_country_prompts():
    P = []
    for ci, c in enumerate(E8):
        for s in SETS:
            for ri, r in enumerate(RELS):
                if s == "MC":
                    opts, L = mc_item(ci, ri)
                    P.append(dict(cat="cty", set=s, ent=ci, rel=ri, text=MC_TPL.format(q=MC_Q[r].format(c=c), o=opts),
                                  rule="letter", letter=L, rule_letter=L, options=opts))
                    continue
                if r not in TPL[s]:
                    continue
                fill = {"es": ES_NAME[c], "dem": ADJ[c], "cue": FACTS[c][0][0]}.get(s, c)
                acc = list(FACTS[c][ri]) + (ES_EXTRA[c][ri] if s == "es" else [])
                P.append(dict(cat="cty", set=s, ent=ci, rel=ri, text=TPL[s][r].format(c=fill), rule="prefix",
                              accepted=acc, rule_acc=list(acc)))
    return P


def other_prompts(key, names, rels_only=None):
    spec = OTHER[key]
    return [dict(cat=key, set="D1", ent=ei, rel=ri, text=spec["templates"][r].format(c=n), rule="prefix",
                 accepted=list(spec["facts"][n][ri]), rule_acc=list(spec["facts"][n][ri]), name=n)
            for ei, n in enumerate(names) for ri, r in enumerate(spec["rels"])]


def select_other(key):
    """JMECH-2 rule: one-token name, clean D1 top-1 valid on every relation, first 8 in list order."""
    spec = OTHER[key]
    names = [n for n in spec["facts"] if len(X.tok(" " + n, add_special_tokens=False).input_ids) == 1]
    P = other_prompts(key, names)
    lg = prompt_logits(prep([p["text"] for p in P]))
    top1 = lg.argmax(-1).tolist()
    if X.dry:
        for p, t in zip(P, top1):
            p["rule_acc"] = [decode(t).strip()]
    ok = np.array([is_correct(p, t) for p, t in zip(P, top1)]).reshape(len(names), len(spec["rels"]))
    sel = [n for i, n in enumerate(names) if ok[i].all()][:8]
    status(f"[{key}] candidates {len(names)}, valid on all relations {int(ok.all(1).sum())}, selected {sel}")
    return sel


def finalize(P):
    for p in P:
        p["cset_ids"] = ([tok1(" " + p["letter"]), tok1(p["letter"])] if p["rule"] == "letter" else ans_set(p["accepted"]))
    for p in P:
        if p["rule"] == "letter":
            comp = {t for L in "ABCD" if L != p["letter"] for t in (tok1(" " + L), tok1(L))}
        else:
            comp = {t for q in P if q["cat"] == p["cat"] and q["set"] == p["set"] and q["rel"] == p["rel"]
                    and q["ent"] != p["ent"] for t in q["cset_ids"]}
        p["comp_ids"] = sorted(comp - set(p["cset_ids"]))
        assert p["comp_ids"], p["text"]
    U = sorted({t for p in P for t in p["cset_ids"] + p["comp_ids"]})
    ui = {t: i for i, t in enumerate(U)}
    for p in P:
        p["cset"], p["comp"] = [ui[t] for t in p["cset_ids"]], [ui[t] for t in p["comp_ids"]]
    return U


# ------------------------------------------------------------------ main pass
def main_pass():
    t0 = time.time()
    # carriers -> data directions
    ctexts, cpos, cent = [], [], []
    for ci, c in enumerate(E8):
        for tpl in X.carriers:
            ids = ids_of(tpl.format(c=c))
            assert ids.count(X.ent[ci]) == 1, (c, tpl)
            ctexts.append(tpl.format(c=c))
            cpos.append(ids.index(X.ent[ci]))
            cent.append(ci)
    X.CPB = prep(ctexts, cpos)
    Hc = residuals(X.CPB, "pos", list(range(X.nL + 1)))                       # [160, nL+1, d]
    cent = torch.tensor(cent, device=X.dev)
    mu = torch.stack([Hc[cent == ci].mean(0) for ci in range(8)])              # [8, nL+1, d]
    raw = torch.stack([mu[ci] - mu[torch.arange(8, device=X.dev) != ci].mean(0) for ci in range(8)])
    X.DATA = unit(raw)                                                          # [8, nL+1, d] by residual index
    ARR["data_raw_norm"] = raw.norm(dim=-1).cpu().numpy()
    ARR["carrier_resid_norm"] = Hc.norm(dim=-1).mean(0).cpu().numpy()
    # lens and rot directions at the edited layers (lens layer L-1 for block L's input)
    X.layers = sorted({L for L, _ in X.top8})
    g = torch.Generator(device=X.dev).manual_seed(SEED)
    ROT = torch.linalg.qr(torch.randn(X.d, X.d, generator=g, device=X.dev)).Q
    X.LENS = [{L: unit(X.WU[X.ent[ci]] @ X.lens[L - 1]) for L in X.layers} for ci in range(8)]
    X.ROTD = [{L: unit(ROT @ X.LENS[ci][L]) for L in X.layers} for ci in range(8)]
    ARR["dir_data"] = np.stack([X.DATA[:, L].cpu().numpy() for L in X.layers], 1)
    ARR["dir_lens"] = np.stack([[X.LENS[ci][L].cpu().numpy() for L in X.layers] for ci in range(8)])
    ARR["dir_cos_lens_data"] = np.array([[float(X.LENS[ci][L] @ X.DATA[ci, L]) for L in X.layers] for ci in range(8)])
    ARR["dir_cos_rot_data"] = np.array([[float(X.ROTD[ci][L] @ X.DATA[ci, L]) for L in X.layers] for ci in range(8)])
    # neighbour by data-direction cosine (mean over the top4 block inputs)
    l4 = [L for L, _ in X.top4]
    cos = torch.stack([X.DATA[:, L] @ X.DATA[:, L].T for L in l4]).mean(0).cpu().numpy()
    ARR["data_cos"] = cos
    nb = [int(np.argmax(np.where(np.arange(8) == t, -np.inf, cos[t]))) for t in range(8)]
    META["neighbour"] = {E8[t]: E8[nb[t]] for t in range(8)}
    META["neighbour_idx"] = nb
    # realized size: projection of each country's clean D1-capital entity residual on every target's directions
    d1cap = [i for i, p in enumerate(X.P) if p["cat"] == "cty" and p["set"] == "D1" and p["rel"] == 0]
    assert [ids_of(X.P[i]["text"])[3] for i in d1cap] == X.ent
    Hd = residuals(prep([X.P[i]["text"] for i in d1cap], [3] * 8), "pos", X.layers)   # [8, nLay, d]
    ARR["proj_data"] = np.stack([[(Hd[:, k] @ X.DATA[t, L]).cpu().numpy() for k, L in enumerate(X.layers)] for t in range(8)])
    ARR["proj_lens"] = np.stack([[(Hd[:, k] @ X.LENS[t][L]).cpu().numpy() for k, L in enumerate(X.layers)] for t in range(8)])
    ARR["d1_entity_resid_norm"] = Hd.norm(dim=-1).cpu().numpy()
    status(f"directions ready ({time.time() - t0:.0f} s); neighbours {META['neighbour']}")

    # head sets
    sets = {"top4": X.top4, "top8": X.top8}
    for i in range(N_RAND):
        rng = np.random.default_rng([SEED, 5, i])
        hs = []
        for L, _ in X.top4:
            excl = {H for L2, H in X.top8 if L2 == L}
            hs.append((L, int(rng.choice([H for H in range(X.nH) if H not in excl]))))
        sets[f"rand{i}"] = hs
    META["head_sets"] = {k: [list(h) for h in v] for k, v in sets.items()}
    X.orig = {L: vW(L).clone() for L in sorted({L for v in sets.values() for L, _ in v})}
    X.restore_skip = max(X.orig)

    arms = [dict(name="clean", t=-1, kind="clean"), dict(name="identity", t=-1, kind="edit", hs="top4", dir="zero"),
            dict(name="whole", t=-1, kind="whole", hs="top4")]
    for t in range(8):
        arms += [dict(name=f"{hs}_{dk}", t=t, kind="edit", hs=hs, dir=dk) for hs, dk in EDIT_DIRS]
        arms += [dict(name="rand4_data", t=t, kind="edit", hs=f"rand{i}", dir="data", draw=i) for i in range(N_RAND)]
        arms += [dict(name=f"rt_{dk}", t=t, kind="runtime", dir=dk) for dk in ["data", "lens"]]
    META["arms"] = arms
    nA, nP, nU = len(arms), len(X.P), len(X.U)
    A = {"top5i": np.zeros((nA, nP, 5), np.int32), "top5p": np.zeros((nA, nP, 5), np.float32),
         "lse": np.zeros((nA, nP), np.float32), "ans": np.zeros((nA, nP, nU), np.float32),
         "maxd": np.zeros(nA, np.float32), "klp": np.zeros((nA, nP), np.float32), "correct": np.zeros((nA, nP), bool),
         "nll": np.zeros((nA, X.n_chunk), np.float32), "kl": np.zeros((nA, X.n_chunk), np.float32)}
    A["edit_ratio"], A["edit_same"] = np.full(nA, np.nan, np.float32), np.ones(nA, bool)
    A["done"] = np.zeros(nA, bool)

    def store(ai, r):
        for k in ["top5i", "top5p", "lse", "ans", "maxd", "klp", "correct", "nll", "kl"]:
            A[k][ai] = r[k]
        A["done"][ai] = True

    store(0, X.clean_res)
    restore_log, ident, edit_fail = [], None, []
    last_beat = time.time()
    for ai, arm in enumerate(arms[1:], start=1):
        t = arm["t"]
        if arm["kind"] == "runtime":
            store(ai, evaluate(rt_fns(t, arm["dir"])))
        else:
            heads = sets[arm["hs"]]
            hl = sorted({L for L, _ in heads})
            if arm["kind"] == "whole":
                Q = None
            elif arm["name"] == "identity":
                Q = dirs_for(0, "data" if X.fail == "ident" else "zero", hl)   # registered failing input of G_ident
            else:
                Q = dirs_for(t, arm["dir"], hl)
            apply_edit(heads, Q)
            ratio, same = check_edit(heads, Q)
            A["edit_ratio"][ai], A["edit_same"][ai] = ratio, same
            ok = ratio <= 1e-5 and same
            if not ok:
                edit_fail.append({"arm": ai, "ratio": ratio, "same": same})
            if X.fail == "none":
                assert ok, ("G_edit", ai, arm, ratio, same)
            store(ai, evaluate())
            if arm["name"] == "top4_data" and E8[t] == "France":
                np.savez(os.path.join(X.out, "edit_France_top4_data.npz"),
                         layer=np.array([L for L, _ in heads]), head=np.array([H for _, H in heads]),
                         row_start=np.array([H * X.hd for _, H in heads]),
                         rows=np.stack([vW(L)[rows(H)].cpu().numpy() for L, H in heads]),
                         direction=np.stack([Q[L][:, 0].cpu().numpy() for L, _ in heads]),
                         note=np.array("v_proj.weight[row_start:row_start+head_dim] of model.layers[layer].self_attn "
                                       "after W[r] <- W[r] - (W[r] d) d^T; direction d = data direction, block input"))
            restore()
        if arm["name"] == "identity":
            ident = float(A["maxd"][ai])
            gate("G_ident", ident <= 1e-3, max_abs_logit_change=ident, nll_change_max=float(
                np.abs(A["nll"][ai] - A["nll"][0]).max()))
        if time.time() - last_beat > 60:
            status(f"  arm {ai}/{nA - 1} {arm['name']} t={t} ({time.time() - t0:.0f} s)")
            last_beat = time.time()
        if ai + 1 == nA or arms[ai + 1]["t"] != t:       # end of a target's arms (or of the shared arms): G_restore
            eq = all(bool(torch.equal(vW(L), O)) for L, O in X.orig.items())
            d = float((prompt_logits(X.PB) - X.ref).abs().max())
            restore_log.append({"after_arm": ai, "weights_equal": eq, "max_abs_logit_diff": d})
            if X.fail == "none":
                assert eq and d <= 1e-5, restore_log[-1]
            ARR.update({f"m_{k}": v for k, v in A.items()})
            META["checks"]["restore_log"] = restore_log
            save()
            status(f"[t={t}] arms done through {ai} ({time.time() - t0:.0f} s); restore check {restore_log[-1]}")
    gate("G_edit", not edit_fail and bool(A["done"].all()), max_ratio=float(np.nanmax(A["edit_ratio"])),
         failures=edit_fail[:5], n_fail=len(edit_fail))
    gate("G_restore", all(r["weights_equal"] and r["max_abs_logit_diff"] <= 1e-5 for r in restore_log),
         max_abs_logit_diff=max(r["max_abs_logit_diff"] for r in restore_log),
         all_weights_equal=all(r["weights_equal"] for r in restore_log), n_checks=len(restore_log))
    META["timing"]["main_arms_s"] = time.time() - t0
    return A, arms, sets


def bank(A, arms):
    """Per target, top4-data arm: the first 2 target prompts whose top-1 changed and the first 2 whose top-1 did not."""
    S = {}
    for ai, arm in enumerate(arms):
        if arm["name"] != "top4_data":
            continue
        t = arm["t"]
        idx = [i for s in SETS for i, p in enumerate(X.P) if p["cat"] == "cty" and p["ent"] == t and p["set"] == s]
        ch = [i for i in idx if A["top5i"][ai, i, 0] != A["top5i"][0, i, 0]]
        un = [i for i in idx if A["top5i"][ai, i, 0] == A["top5i"][0, i, 0]]
        pick = ch[:2] + un[:2]
        pick += [i for i in ch[2:] + un[2:] if i not in pick][:4 - len(pick)]
        tp = lambda a, i: [[decode(int(j)), round(float(q), 4)] for j, q in zip(A["top5i"][a, i], A["top5p"][a, i])]
        S[E8[t]] = {"n_changed_top1": len(ch), "n_target_prompts": len(idx), "samples": [
            {"prompt": X.P[i]["text"], "set": X.P[i]["set"], "relation": RELS[X.P[i]["rel"]],
             "top1_changed": i in ch, "clean_correct": bool(A["correct"][0, i]), "edited_correct": bool(A["correct"][ai, i]),
             "clean_top5": tp(0, i), "edited_top5": tp(ai, i)} for i in pick]}
    json.dump(S, open(os.path.join(X.out, "samples.json"), "w"), indent=1, ensure_ascii=False)


# ------------------------------------------------------------------ second pass (SPEC addendum B, C)
def lens_readout(R_last, R_pos, P12):
    """R_* [N, nL+1, d] residuals by index; lens layer l reads block l's output (index l+1)."""
    nl = len(X.lens)
    out = np.zeros((4, len(P12), nl), np.float32)          # rank_ans, logit_ans, rank_ent, logit_ent
    entt = torch.tensor([X.ent[p["ent"]] for p in P12], device=X.dev)
    for l in range(nl):
        for which, R in ((0, R_last), (2, R_pos)):
            ll = X.model.lm_head(X.model.model.norm(R[:, l + 1] @ X.lens[l].T))
            if which == 0:
                best = torch.stack([ll[i, p["cset_ids"]].max() for i, p in enumerate(P12)])
            else:
                best = ll[torch.arange(len(P12), device=X.dev), entt]
            out[which, :, l] = (ll > best[:, None]).sum(-1).cpu().numpy()
            out[which + 1, :, l] = best.cpu().numpy()
    return out


def dla(PB, ans_ids, r_fix=None):
    """Direct contribution of embedding, every head, every MLP block to the answer logit at the last token.
    Head (L, H): g_pa * (W_O[:, H] z_H) / rms(y_L); final norm frozen at r_fix (or the forward's own RMS)."""
    nC = 1 + X.nL * X.nH + X.nL
    out = torch.zeros(PB.n, nC, device=X.dev)
    rfin, actual = torch.zeros(PB.n, device=X.dev), torch.zeros(PB.n, device=X.dev)
    gf, epsf = X.model.model.norm.weight, X.model.model.norm.variance_epsilon
    for ii, t, last, _ in PB.batches:
        ar = torch.arange(len(ii), device=X.dev)
        rec, hooks = {}, []
        grab = lambda key: (lambda m, a, kw: rec.__setitem__(key, (a[0] if a else kw["hidden_states"])[ar, last].clone()))
        hooks.append(X.blocks[0].register_forward_pre_hook(grab("emb"), with_kwargs=True))
        hooks.append(X.model.model.norm.register_forward_pre_hook(grab("fin"), with_kwargs=True))
        for L in range(X.nL):
            op = X.blocks[L].self_attn.o_proj
            hooks.append(op.register_forward_pre_hook(lambda m, a, L=L: rec.__setitem__(("z", L), a[0][ar, last].clone())))
            hooks.append(op.register_forward_hook(lambda m, a, o, L=L: rec.__setitem__(("y", L), o[ar, last].clone())))
            hooks.append(X.blocks[L].post_feedforward_layernorm.register_forward_hook(
                lambda m, a, o, L=L: rec.__setitem__(("m", L), o[ar, last].clone())))
        X.model.model(input_ids=t, use_cache=False)
        for h in hooks:
            h.remove()
        fin = rec["fin"]
        rms = (fin.pow(2).mean(-1) + epsf).sqrt()
        r = r_fix[ii] if r_fix is not None else rms
        a_ids = ans_ids[ii]
        u = gf * X.WU[a_ids] / r[:, None]
        o = torch.zeros(len(ii), nC, device=X.dev)
        o[:, 0] = (u * rec["emb"]).sum(-1)
        for L in range(X.nL):
            b = X.blocks[L]
            y = rec[("y", L)]
            ry = (y.pow(2).mean(-1) + b.post_attention_layernorm.variance_epsilon).sqrt()
            bb = ((b.post_attention_layernorm.weight * u) / ry[:, None]) @ b.self_attn.o_proj.weight
            o[:, 1 + L * X.nH:1 + (L + 1) * X.nH] = (bb.view(-1, X.nH, X.hd) * rec[("z", L)].view(-1, X.nH, X.hd)).sum(-1)
            o[:, 1 + X.nL * X.nH + L] = (u * rec[("m", L)]).sum(-1)
        out[ii], rfin[ii] = o, rms
        actual[ii] = X.model.lm_head(X.model.model.norm(fin))[ar, a_ids]
    return out, rfin, actual


def second_pass(sets):
    t0 = time.time()
    i12 = [i for i, p in enumerate(X.P) if p["cat"] == "cty" and p["set"] in ("D1", "D2")]
    P12 = [X.P[i] for i in i12]
    pos12 = []
    for p in P12:
        ids = ids_of(p["text"])
        assert ids.count(X.ent[p["ent"]]) == 1, p["text"]
        pos12.append(ids.index(X.ent[p["ent"]]))
    PB12 = prep([p["text"] for p in P12], pos12)
    allidx = list(range(X.nL + 1))
    b2 = [l + 1 for l in X.b2_layers]                       # block outputs -> residual index
    b3 = X.b3_layer + 1
    # discovery set: per country 20 carriers + 4 discovery questions (relation order)
    dtexts, dent, drel = [], [], []
    for ci, c in enumerate(E8):
        for tpl in X.carriers:
            dtexts.append(tpl.format(c=c)); dent.append(ci); drel.append(-1)
        for ri, r in enumerate(RELS):
            dtexts.append(DISCQ[r].format(c=c)); dent.append(ci); drel.append(ri)
    DPB = prep(dtexts)
    dent, drel = np.array(dent), np.array(drel)
    rel12 = np.array([p["rel"] for p in P12])
    ent12 = np.array([p["ent"] for p in P12])
    # clean model
    Rl, Rp = residuals(PB12, "last", allidx), residuals(PB12, "pos", allidx)
    Dc = residuals(DPB, "last", b2)                          # [192, 4, d]
    W2 = torch.zeros(8, 4, len(b2), X.d, device=X.dev)      # w[t, r, layer]
    for t in range(8):
        for r in range(4):
            keep = drel != r
            mt = Dc[torch.from_numpy((dent == t) & keep).to(X.dev)].mean(0)
            mo = Dc[torch.from_numpy((dent != t) & keep).to(X.dev)].mean(0)
            W2[t, r] = unit(mt - mo)
    rel_t = torch.from_numpy(rel12).to(X.dev)
    proj = lambda R, t: torch.einsum("pkd,pkd->pk", W2[t, rel_t], R[:, b2])      # [64, 4] onto target t's w
    ADD["b2_clean"] = torch.stack([proj(Rl, t) for t in range(8)]).cpu().numpy()  # [8 targets, 64, 4]
    models = [("clean", -1)] + [(a, t) for t in range(8) for a in ("top4_data", "top4_both")]
    ADD["lens"] = np.zeros((len(models), 4, len(P12), len(X.lens)), np.float32)
    ADD["lens"][0] = lens_readout(Rl, Rp, P12)
    ADD["b2_edit"] = np.zeros((len(models), len(P12), len(b2)), np.float32)
    nU = len(X.U)
    conds = ["edited", "tgt_a1", "tgt_a2", "ctl_a1", "ctl_a2"]
    ADD["steer_ans"] = np.zeros((len(models), len(conds), len(P12), nU), np.float32)
    ADD["steer_correct"] = np.zeros((len(models), len(conds), len(P12)), bool)
    ADD["steer_s"], ADD["steer_ctl"] = np.zeros(len(models), np.float32), np.zeros(len(models), np.int32)
    ADD["steer_u_norm"] = np.zeros((len(models), 2), np.float32)
    lg = prompt_logits(PB12)
    ADD["clean12_ans"] = lg[:, X.Ut].cpu().numpy()
    ADD["clean12_correct"] = np.array([is_correct(p, int(lg[i].argmax())) for i, p in enumerate(P12)])
    # C: clean component contributions on the 32 country D1 prompts
    i1 = [i for i in i12 if X.P[i]["set"] == "D1"]
    P1 = [X.P[i] for i in i1]
    PB1 = prep([p["text"] for p in P1])
    ans1 = X.ref[torch.tensor(i1, device=X.dev)].argmax(-1)
    dc, rc, ac = dla(PB1, ans1)
    ADD["dla_clean"], ADD["dla_r_clean"], ADD["dla_logit_clean"] = dc.cpu().numpy(), rc.cpu().numpy(), ac.cpu().numpy()
    ADD["dla_ans"] = ans1.cpu().numpy()
    err = float((dc.sum(-1) - ac).abs().max())
    META["checks"]["dla_clean_sum_vs_logit_max_abs"] = err
    status(f"second pass: clean readouts done; DLA clean sum vs logit max |diff| = {err:.2e}")
    if X.fail == "none":
        assert err <= 1e-3, err
    ADD["dla_edit"] = np.zeros((8, len(P1), dc.shape[1]), np.float32)
    ADD["dla_logit_edit"] = np.zeros((8, len(P1)), np.float32)
    for mi, (aname, t) in enumerate(models[1:], start=1):
        Q = dirs_for(t, aname.split("_")[1], sorted({L for L, _ in X.top4}))
        apply_edit(X.top4, Q)
        ratio, same = check_edit(X.top4, Q)
        if X.fail == "none":
            assert ratio <= 1e-5 and same, (ratio, same)
        Rle, Rpe = residuals(PB12, "last", allidx), residuals(PB12, "pos", allidx)
        ADD["lens"][mi] = lens_readout(Rle, Rpe, P12)
        ADD["b2_edit"][mi] = proj(Rle, t).cpu().numpy()
        # B3: steering on the edited model
        De = residuals(DPB, "last", [b3])[:, 0]
        tc = (t + 1) % 8
        u = {c: unit(De[torch.from_numpy(dent == c).to(X.dev)].mean(0) - De[torch.from_numpy(dent != c).to(X.dev)].mean(0))
             for c in (t, tc)}
        hc = Rl[:, b3]                                       # clean, block-22 output, last token
        m_t = torch.from_numpy(ent12 == t).to(X.dev)
        s = float((hc[m_t] @ u[t]).mean() - (hc[~m_t] @ u[t]).mean())
        ADD["steer_s"][mi], ADD["steer_ctl"][mi] = s, tc
        for ci, (c, al) in enumerate([(None, 0), (t, 1), (t, 2), (tc, 1), (tc, 2)]):
            mk = None
            if c is not None:
                v = al * s * u[c]

                def mk(last, v=v):
                    def fn(h):
                        h = h.clone()
                        h[torch.arange(h.shape[0], device=X.dev), last] += v
                        return h
                    return {X.b3_layer: fn}
            lg = prompt_logits(PB12, mk)
            ADD["steer_ans"][mi, ci] = lg[:, X.Ut].cpu().numpy()
            ADD["steer_correct"][mi, ci] = [is_correct(p, int(lg[i].argmax())) for i, p in enumerate(P12)]
        if aname == "top4_data":
            de, _, ae = dla(PB1, ans1, rc)
            ADD["dla_edit"][t], ADD["dla_logit_edit"][t] = de.cpu().numpy(), ae.cpu().numpy()
        restore()
        status(f"second pass: {aname} t={E8[t]} done ({time.time() - t0:.0f} s)")
    eq = all(bool(torch.equal(vW(L), O)) for L, O in X.orig.items())
    META["checks"]["second_pass_restored"] = eq
    meta = {"prompts12": i12, "prompts_d1": i1, "models": models, "conds": conds, "b2_layers_block_output": X.b2_layers,
            "b3_layer_block_output": X.b3_layer, "lens_layers": sorted(X.lens), "discovery_texts": dtexts,
            "discovery_ent": dent.tolist(), "discovery_rel": drel.tolist(), "pos12": pos12,
            "dla_components": ["embedding"] + [f"L{L}H{H}" for L in range(X.nL) for H in range(X.nH)]
            + [f"MLP{L}" for L in range(X.nL)], "dla_ans_tokens": [decode(int(a)) for a in ADD["dla_ans"]],
            "lens_readout_rows": ["rank_ans", "logit_ans", "rank_ent", "logit_ent"], "restored": eq,
            "seconds": time.time() - t0}
    np.savez(os.path.join(X.out, "add_arrays.npz"), **ADD)
    json.dump(meta, open(os.path.join(X.out, "add_meta.json"), "w"), indent=1, ensure_ascii=False)
    status(f"second pass written ({time.time() - t0:.0f} s); weights restored {eq}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--pbs", type=int, default=128, help="prompt batch size")
    ap.add_argument("--wbs", type=int, default=4, help="WikiText chunks per forward")
    ap.add_argument("--fail", default="none", choices=["none", "ident", "edit", "restore", "base", "holdout"])
    ap.add_argument("--skip-second", action="store_true")
    a = ap.parse_args()
    assert a.fail == "none" or a.dry
    os.makedirs(a.out, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    X.out, X.dry, X.fail, X.pbs, X.wbs = a.out, a.dry, a.fail, a.pbs, a.wbs
    X.shift = 1 if a.fail == "edit" else 0
    X.dev = "cuda" if torch.cuda.is_available() else "cpu"
    X.dec = {}
    t_start = time.time()
    X.top4, X.top8 = (TOP4_DRY, TOP8_DRY) if a.dry else (TOP4_REAL, TOP8_REAL)
    X.band = [2, 3, 4] if a.dry else list(range(12, 30))
    X.b2_layers, X.b3_layer = ([1, 2, 3, 4], 3) if a.dry else ([18, 22, 26, 30], 22)
    X.n_chunk, X.chunk = (4, 32) if a.dry else (40, 256)

    # G_holdout on strings, before anything else
    X.carriers = CARRIERS + ([TPL["D1"]["capital"]] if a.fail == "holdout" else [])
    ok, bad = holdout_check(X.carriers)
    gate("G_holdout", ok, violations=bad[:10], n_violations=len(bad))

    from transformers import AutoTokenizer
    X.tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_SHA)
    X.chunks, wiki_info = load_wiki()
    status(f"WikiText chunks {tuple(X.chunks.shape)} {wiki_info.get('source')}")
    _, X.model, X.lens = load(a.dry)
    X.blocks, X.WU = X.model.model.layers, X.model.lm_head.weight
    cfg = X.model.config
    X.nL, X.nH, X.d, X.V = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.hidden_size, X.WU.shape[0]
    X.hd = X.d // X.nH
    assert X.blocks[0].self_attn.head_dim == X.hd and len(X.lens) == X.nL - 1
    import transformers
    META.update({"model": MODEL, "model_sha": MODEL_SHA, "lens": f"{LENS_REPO}@{LENS_SHA}/{LENS_FILE}", "dry": a.dry,
                 "fail": a.fail, "dtype": "float32", "attn_implementation": "eager", "bos": BOS, "nL": X.nL, "nH": X.nH,
                 "head_dim": X.hd, "num_key_value_heads": cfg.num_key_value_heads, "band": X.band,
                 "top4": X.top4, "top8": X.top8, "e8": E8, "rels": RELS, "sets": SETS, "wiki": wiki_info,
                 "n_chunk": X.n_chunk, "chunk": X.chunk, "carriers": X.carriers, "source": source_facts(),
                 "torch": torch.__version__, "transformers": transformers.__version__,
                 "gpu": torch.cuda.get_device_name(0) if X.dev == "cuda" else "cpu"})
    status(f"loaded dry={a.dry} fail={a.fail} device={X.dev} nL={X.nL} nH={X.nH} kv_heads={cfg.num_key_value_heads} "
           f"({time.time() - t_start:.0f} s); source {META['source']['v_proj_line']}")

    # prompts, clean pass
    X.ent = [tok1(" " + c) for c in E8]
    sel = {k: select_other(k) for k in OTHER}
    X.P = build_country_prompts() + [p for k in OTHER for p in other_prompts(k, sel[k])]
    X.U = finalize(X.P)
    X.Ut = torch.tensor(X.U, device=X.dev)
    X.PB = prep([p["text"] for p in X.P])
    X.ref = prompt_logits(X.PB)
    X.ref_lp = X.ref.log_softmax(-1)
    top1 = X.ref.argmax(-1).tolist()
    if a.dry:                       # dry: the rule's accepted answer is the clean top-1 (answer-token sets stay real)
        for p, t in zip(X.P, top1):
            if p["rule"] == "letter":
                p["rule_letter"] = decode(t).strip()
            else:
                p["rule_acc"] = [decode(t).strip()]
    if a.fail == "base":
        X.P[0]["rule_acc"] = ["zzzz"]                   # France, D1, capital: registered failing input of G_base
    assert X.P[0]["set"] == "D1" and X.P[0]["ent"] == 0 and X.P[0]["rel"] == 0
    X.lpc = torch.empty(X.n_chunk, X.chunk, X.V, device=X.dev)
    nll0, _ = wiki_eval(ref=True)
    top = X.ref.softmax(-1).topk(5, -1)
    X.clean_res = {"top5i": top.indices.cpu().numpy().astype(np.int32), "top5p": top.values.cpu().numpy(),
                   "lse": X.ref.logsumexp(-1).cpu().numpy(), "ans": X.ref[:, X.Ut].cpu().numpy(), "maxd": 0.0,
                   "klp": np.zeros(len(X.P), np.float32), "nll": nll0, "kl": np.zeros(X.n_chunk, np.float32),
                   "correct": np.array([is_correct(p, t) for p, t in zip(X.P, top1)])}
    ppl = float(np.exp(nll0.mean()))
    d1 = [i for i, p in enumerate(X.P) if p["cat"] == "cty" and p["set"] == "D1"]
    valid = bool(X.clean_res["correct"][d1].all())
    info = {"d1_valid": [[E8[X.P[i]["ent"]], RELS[X.P[i]["rel"]], bool(X.clean_res["correct"][i])] for i in d1],
            "clean_ppl": ppl, "selected": sel}
    ok = valid and np.isfinite(ppl)
    if not a.dry:
        ref_ids = [E2_REF[E8[X.P[i]["ent"]]][X.P[i]["rel"]][0] for i in d1]
        ref_lg = np.array([E2_REF[E8[X.P[i]["ent"]]][X.P[i]["rel"]][2] for i in d1])
        got_lg = np.array([float(X.ref[i, r]) for i, r in zip(d1, ref_ids)])
        info.update(top1_equal_e2=[top1[i] for i in d1] == ref_ids,
                    max_abs_logit_diff_e2=float(np.abs(got_lg - ref_lg).max()), selection_equal_e2=sel == E2_SEL)
        ok = ok and info["top1_equal_e2"] and info["max_abs_logit_diff_e2"] <= 1e-3 and info["selection_equal_e2"]
    else:
        info["e2_comparison"] = "skipped (dry: random model)"
    gate("G_base", ok, **info)
    ARR["ppl_clean"] = np.array(ppl)
    META["prompts"] = [{k: v for k, v in p.items()} for p in X.P]
    META["answer_ids"], META["answer_tokens"] = X.U, [decode(t) for t in X.U]
    META["timing"]["clean_s"] = time.time() - t_start
    save()

    A, arms, sets = main_pass()
    bank(A, arms)
    toks = sorted({int(t) for t in np.unique(A["top5i"])})
    META["vocab_top5"] = {t: decode(t) for t in toks}
    META["timing"]["total_main_s"] = time.time() - t_start
    save()
    status("MAIN DONE")
    if not a.skip_second:
        second_pass(sets)
    META["timing"]["total_s"] = time.time() - t_start
    save()
    status("DONE")


if __name__ == "__main__":
    main()
