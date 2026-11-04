"""MECHANICS reader request set (studies/mechanics/SPEC_mechanics.md §2, the reader). Builds the request file for `neurons_llm.py run-batch`;
sends nothing. Offline: the bank's JSON and npz, the harvest bank's stats (q999 per pole), numpy; no model, no API, no corpus read.

    python3 -I studies/mechanics/scripts/build_items.py --bank <out> [--stats <harvest t15 stats dir>] [--out <out>/reader] [--dry-run]
        # writes <out>/reader/explain/requests/mech-coherence.jsonl, <out>/reader/keys/mech-coherence.jsonl, <out>/reader/manifest.json;
        # --dry-run renders everything, prints three requests (the first real set, the first same_doc, the first mixed) and writes nothing

Real sets, one per neuron, one pole per neuron (the pole with the larger stats q999, ties to the + pole; its max is asserted equal to the bank's s):
  induction   the job's induction family in its order (E descending) restricted to E above the frozen line, the first 60;
  position    the job's position family (P descending) restricted to P above the frozen line, the first 60, neurons already taken skipped;
  unexpected  the job's unexpected family (R descending; each asserted unexpected under the frozen lines), the first 60, as many as exist;
  random      the job's layer-matched random family, drawn to the chosen induction neurons' layer counts (default_rng(6), within each layer without
              replacement); a random neuron that is also selected by another family is kept (a random draw) and counted.
  Each set is the pole's contexts of ranks 0 to 11 (the top 12) from contexts/<pole>.jsonl, rendered as judge_items.Corpus.marked renders:
  before ⟦token⟧ after with line breaks as ↵, from the job's 64-before / 16-after text (neurons_harvest.context; the OLMo-3 tokenizer's
  clean_up_tokenization_spaces is false, as Corpus.marked decodes).
Controls, blind in the same batch, from the same contexts bank, the same default_rng(6) after the random draw (E3r's constructions, no bands):
  same_doc  a real set's pole (all its banked contexts) whose most frequent (marked-token string, document) pair holds at least 6 passages (ties by
            first rank) gives one set of those passages (rank order, cap 12); one permutation of the candidates sorted by set id, the first 30 with
            distinct poles.
  mixed     one permutation of the real sets sorted by set id; each untaken set paired with the first later untaken set of another neuron whose
            first-6-by-rank marked-token strings share none with it; 30 pairs; the 12 passages permuted within the set.
Ids: a separate numpy default_rng(6) permutation -> judge:mech:<6 digits>, so an id does not tell its kind; the key file is written apart.
Question, system line, format line, schema and max_tokens: SPEC3 Stage 1's, from studies/reuse/scripts/judge_items.py (--mode coherence), asserted
equal to E3r's manifest; model, temperature and effort from infra/pg/settings/anthropic_sonnet55_high.json (no model name is typed here).
"""
import argparse
import collections
import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/reuse/scripts"))
sys.path.insert(0, str(REPO / "studies/mechanics/scripts"))
import judge_items as JI  # noqa: E402
import verdict_mechanics as VM  # noqa: E402

BATCH, PREFIX, SEED = "mech-coherence", "mech", 6
N_SET, CAP, MIN_SIDE, N_MIXED_SIDE = 60, JI.CAP, JI.MIN_SIDE, JI.N_MIXED_SIDE
READ_FAMILIES = ("induction", "position", "unexpected", "random")
HARVEST_STATS = REPO.parent / "interp_research-neurons-harvest/bank/neurons/w3/grid/1/out/t15_step1413814/stats"
E3R_MANIFEST = REPO / "studies/instruments/results/e3r/manifest.json"
E3R_USAGE = REPO / "studies/instruments/results/e3r/explain/responses/inst3r-coherence.usage.jsonl"
SETTINGS = REPO / "infra/pg/settings/anthropic_opus55_high.json"  # the user's order of 2026-11-04 14:19 CST: API calls on Opus only


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def passage(c: dict) -> str:
    t = JI.one_line(c["before"]) + "⟦" + JI.one_line(c["token"]) + "⟧" + JI.one_line(c["after"])
    assert t.count("⟦") == 1 and t.count("⟧") == 1, (c["pole"], c["rank"], t[-120:])
    return t


def read_contexts(bank: dict, pole: str, row: int) -> list:
    ctx = [json.loads(x) for x in (bank["out"] / "contexts" / f"{pole}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [c["rank"] for c in ctx] == list(range(len(ctx))) and all(c["pole"] == pole for c in ctx), pole
    tok = bank["flags"]["tok"][row]
    assert [c["tok"] for c in ctx] == [int(t) for t in tok[:len(ctx)]] and (tok[len(ctx):] < 0).all(), (pole, "jsonl and flags.npz differ")
    for c in ctx:
        c["token_string"] = JI.one_line(c["token"])
        c["text"] = passage(c)
    return ctx


def select(bank: dict, fl: dict, rng) -> tuple:
    fam = bank["families"]["families"]
    taken, sel, avail = set(), {}, {}
    for f, key in (("induction", "E"), ("position", "P"), ("unexpected", "unexpected")):
        ok = [tuple(c) for c in fam[f] if fl[key][c[0], c[1]]]
        if f == "unexpected":
            assert len(ok) == len(fam[f]), "a job-unexpected neuron is flagged under the frozen lines"
        avail[f] = {"family": len(fam[f]), "above_line": len(ok)}
        sel[f] = [c for c in ok if c not in taken][:N_SET]
        taken |= set(sel[f])
    per = collections.Counter(L for L, _ in sel["induction"])
    rnd = [tuple(c) for c in fam["random"]]
    sel["random"] = []
    for L in sorted(per):
        pool = [c for c in rnd if c[0] == L]
        assert len(pool) >= per[L], (L, len(pool), per[L], "the random family holds too few neurons in this layer")
        sel["random"] += sorted(pool[i] for i in rng.choice(len(pool), per[L], replace=False))
    avail["random"] = {"family": len(fam["random"]), "also_selected_in_another_family": len(set(sel["random"]) & taken)}
    return sel, avail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--stats", default=str(HARVEST_STATS), help="the harvest bank's stats/ (q999 per pole) the job read")
    ap.add_argument("--out", default=None, help="default <bank>/reader (--floors bank: <bank>/reader_floors_bank)")
    ap.add_argument("--floors", choices=("frozen", "bank"), default="frozen")
    ap.add_argument("--n-control", type=int, default=JI.N_CONTROL)
    ap.add_argument("--settings", default=str(SETTINGS))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out) if a.out else pathlib.Path(a.bank) / ("reader" if a.floors == "frozen" else "reader_floors_bank")
    bank = VM.load_bank(a.bank)
    m, sig = bank["metrics"], bank["sig"]
    if a.floors == "bank" or a.n_control != JI.N_CONTROL:
        assert m["t"] == "dry", "--floors bank and --n-control are dry-run settings only"
    floors = VM.FLOORS if a.floors == "frozen" else m["plan"]["floors"]
    ln = VM.lines(sig, floors)
    fl = VM.flag_masks(sig, ln)

    # ------------------------------------------------------------------------ settings and question, asserted against E3r
    assert JI.MODES["coherence"][1] == (64, 16)
    assert f'Question, fixed: "{JI.COH_QUESTION}"' in (REPO / "studies/reuse/SPEC3_phase0.md").read_text(), "the coherence question differs from SPEC3 §3"
    settings, e3r = json.loads(pathlib.Path(a.settings).read_text()), json.loads(E3R_MANIFEST.read_text())
    assert settings["backend"] == "anthropic" and settings["effort"] == "high", (a.settings, settings["backend"], settings["effort"])
    model, temp = settings["models"]["judge"], settings["temperature"]
    assert (temp, settings["effort"]) == (e3r["settings"]["temperature"], e3r["settings"]["effort"]), "temperature or effort differ from E3r's"
    PRICE_IN, PRICE_OUT = {"claude-opus-5-5": (2.0, 10.0)}.get(model, (JI.PRICE_IN, JI.PRICE_OUT))  # Batch prices per million tokens; Opus 5.5 $4/$20 standard, half through Batches
    print(f"MODEL {model} (E3r ran on {e3r['settings']['model']}); batch prices ${PRICE_IN} in / ${PRICE_OUT} out per million")
    assert (e3r["question"], e3r["system"], e3r["format_line"], e3r["schema"], e3r["max_tokens"]) == \
           (JI.COH_QUESTION, JI.COH_SYSTEM, JI.COH_FORMAT, JI.COH_SCHEMA, JI.MAX_TOKENS), "question, system, format, schema or max_tokens differ from E3r's"

    # ------------------------------------------------------------------------ real sets
    rng = np.random.default_rng(SEED)
    sel, avail = select(bank, fl, rng)
    fr = bank["flags"]
    row_of = {(int(L), int(k), int(s)): i for i, (L, k, s) in enumerate(zip(fr["layer"], fr["neuron"], fr["sign"]))}
    fg = bank["flagged"]
    mem_of = {(int(L), int(k)): [f for f, x in zip(VM.FAMILIES, mem) if x] for L, k, mem in zip(fg["layer"], fg["neuron"], fg["member"])}
    q999 = {}
    sets = []
    for f in READ_FAMILIES:
        for L, k in sel[f]:
            if L not in q999:
                with np.load(pathlib.Path(a.stats) / f"layer_{L:02d}.npz") as z:
                    q999[L] = z["q999"]
            q = q999[L][k].astype(np.float64)
            assert np.float32(q.max()) == sig["s"][L, k], (L, k, q, sig["s"][L, k], "the stats are not the bank the job read")
            sg = 0 if q[0] >= q[1] else 1
            pole = f"L{L:02d}N{k}{'+-'[sg]}"
            allc = read_contexts(bank, pole, row_of[(L, k, sg)])
            assert len(allc) >= MIN_SIDE, (pole, len(allc))
            sets.append({"set_id": f"{f}:{pole}", "family": f, "pole": pole, "layer": L, "neuron": k, "sign": "+-"[sg], "q999": q.tolist(),
                         "E": float(sig["E"][L, k]), "P": float(sig["P"][L, k]), "R": float(sig["R"][L, k]),
                         "job_families": mem_of[(L, k)],
                         "all": allc, "contexts": allc[:CAP]})

    # ------------------------------------------------------------------------ controls (E3r's constructions on these sets)
    by_id = sorted(sets, key=lambda s: s["set_id"])
    cands = []
    for s in by_id:
        (ts, d), n_top = collections.Counter((x["token_string"], x["doc"]) for x in s["all"]).most_common(1)[0]
        if n_top >= MIN_SIDE:
            cands.append({"set_id": s["set_id"], "pole": s["pole"], "token_string": ts, "doc": d, "n_matching": n_top,
                          "contexts": [x for x in s["all"] if (x["token_string"], x["doc"]) == (ts, d)][:CAP]})
    perm = rng.permutation(len(cands))
    controls, sd_poles = [], set()
    for i in perm:
        c = cands[i]
        if len(controls) == a.n_control or c["pole"] in sd_poles:
            continue
        sd_poles.add(c["pole"])
        gaps = np.diff(sorted(x["tok"] for x in c["contexts"]))
        controls.append({"kind": "same_doc", "constructed": "coherent", "from_sets": [c["set_id"]], "pole": c["pole"], "token_string": c["token_string"],
                         "doc": c["doc"], "n_matching": c["n_matching"], "min_gap_tokens": int(gaps.min()), "contexts": c["contexts"]})
    assert len(controls) == a.n_control, (len(cands), a.n_control, "too few same-token-same-document candidates")
    assert all(len({x["doc"] for x in c["contexts"]}) == 1 and len({x["token_string"] for x in c["contexts"]}) == 1 for c in controls)
    perm, used, pairs = list(rng.permutation(len(by_id))), set(), []
    for ii, i in enumerate(perm):
        if len(pairs) == a.n_control:
            break
        s = by_id[i]
        if s["pole"] in used:
            continue
        sa = {x["token_string"] for x in s["contexts"][:N_MIXED_SIDE]}
        for j in perm[ii + 1:]:
            o = by_id[j]
            if o["pole"] in used or (o["layer"], o["neuron"]) == (s["layer"], s["neuron"]) or sa & {x["token_string"] for x in o["contexts"][:N_MIXED_SIDE]}:
                continue
            used |= {s["pole"], o["pole"]}
            pairs.append((s, o))
            break
    assert len(pairs) == a.n_control, (len(pairs), a.n_control, "too few disjoint pairs for the mixed controls")
    for s, o in pairs:
        ctx = [{**x, "side": "A"} for x in s["contexts"][:N_MIXED_SIDE]] + [{**x, "side": "B"} for x in o["contexts"][:N_MIXED_SIDE]]
        ctx = [ctx[i] for i in rng.permutation(len(ctx))]
        controls.append({"kind": "mixed", "constructed": "mixed", "from_sets": [s["set_id"], o["set_id"]], "pole": None, "token_string": None, "contexts": ctx})

    # ------------------------------------------------------------------------ rows, ids, requests, keys
    rows = [{"kind": "real", "constructed": None, "ctx": s["contexts"],
             "key": {k: s[k] for k in ("set_id", "family", "pole", "layer", "neuron", "sign", "q999", "E", "P", "R", "job_families")}} for s in sets]
    for c in controls:
        extra = {"from_side": [x["side"] for x in c["contexts"]], "from_poles": [x["pole"] for x in c["contexts"]]} if c["kind"] == "mixed" else \
                {k: c[k] for k in ("doc", "n_matching", "min_gap_tokens")}
        rows.append({"kind": c["kind"], "constructed": c["constructed"], "ctx": c["contexts"],
                     "key": {"family": None, "from_sets": c["from_sets"], "pole": c["pole"], "token_string": c["token_string"], **extra}})
    n = len(rows)
    number = np.random.default_rng(SEED).permutation(n)
    reqs, keys = [], []
    for i, r in enumerate(rows):
        assert MIN_SIDE <= len(r["ctx"]) <= CAP, (r["key"], len(r["ctx"]))
        rid = f"judge:{PREFIX}:{number[i]:06d}"
        reqs.append(JI.make_request(rid, "judge", model, temp, JI.MAX_TOKENS, JI.COH_SYSTEM, JI.coh_user_text(JI.COH_QUESTION, [x["text"] for x in r["ctx"]]),
                                    JI.COH_SCHEMA))
        keys.append({"id": rid, "kind": r["kind"], "constructed": r["constructed"], "n": len(r["ctx"]), **r["key"], "ranks": [x["rank"] for x in r["ctx"]],
                     "tok": [x["tok"] for x in r["ctx"]], "doc": [x["doc"] for x in r["ctx"]], "token_strings": [x["token_string"] for x in r["ctx"]]})
    cnt = dict(collections.Counter(k["kind"] for k in keys))
    by_fam = {f: len(sel[f]) for f in READ_FAMILIES}

    # ------------------------------------------------------------------------ estimate (judge_items' formula) and E3r's billed calibration
    tin = np.array([len(q["system"]) + len(q["user"]) for q in reqs]) / JI.CHARS_PER_TOKEN
    use = [json.loads(x) for x in E3R_USAGE.read_text().splitlines() if x.strip()]
    billed_in = sum(u["prompt_tokens"] + (u["cache_creation_input_tokens"] or 0) + (u["cache_read_input_tokens"] or 0) for u in use)
    est = {"chars_per_token": JI.CHARS_PER_TOKEN, "input_tokens_total": int(tin.sum()), "input_tokens_per_request_mean": float(tin.mean()),
           "input_tokens_per_request_max": float(tin.max()), "output_tokens_per_request_expected": JI.OUT_EXPECTED_V2, "output_tokens_per_request_high": JI.OUT_HIGH,
           "dollars_expected": float(tin.sum() / 1e6 * PRICE_IN + n * JI.OUT_EXPECTED_V2 / 1e6 * PRICE_OUT),
           "dollars_high": float(tin.sum() / 1e6 * PRICE_IN + n * JI.OUT_HIGH / 1e6 * PRICE_OUT),
           "dollars_ceiling_max_tokens": float(tin.sum() / 1e6 * PRICE_IN + n * JI.MAX_TOKENS / 1e6 * PRICE_OUT),
           "prices": f"${PRICE_IN} / ${PRICE_OUT} per M input / output tokens ({model} Batch); input counted uncached",
           "calibration_e3r": {"billed_over_estimated_input": billed_in / e3r["estimate"]["input_tokens_total"],
                               "billed_output_tokens_per_request_mean": sum(u["completion_tokens"] for u in use) / len(use), "n_requests": len(use),
                               "usage": JI.rel(E3R_USAGE)}}
    print(f"{n} requests ({cnt}); real sets by family {by_fam} (wanted {N_SET} each; available {avail}); floors {a.floors} {floors}"
          + ("  [DRY-RUN DEMONSTRATION, NOT THE FROZEN RULE]" if a.floors == "bank" else ""))
    print(f"input {est['input_tokens_total']:,} tokens ({est['input_tokens_per_request_mean']:.0f} mean, {est['input_tokens_per_request_max']:.0f} max per request, "
          f"{JI.CHARS_PER_TOKEN} chars/token; E3r billed / estimated {est['calibration_e3r']['billed_over_estimated_input']:.3f}); output "
          f"{JI.OUT_EXPECTED_V2} expected / {JI.OUT_HIGH} high per request; ${est['dollars_expected']:.2f} expected, ${est['dollars_high']:.2f} high, "
          f"${est['dollars_ceiling_max_tokens']:.2f} if every reply used max_tokens {JI.MAX_TOKENS}")
    if a.dry_run:
        for kind in ("real", "same_doc", "mixed"):
            i = next(i for i, r in enumerate(rows) if r["kind"] == kind)
            q = reqs[i]
            print(f"--- REQUEST {q['id']} ({kind}{', ' + rows[i]['key']['set_id'] if kind == 'real' else ''}); model {q['model']}, temperature "
                  f"{q['temperature']}, max_tokens {q['max_tokens']}\nSYSTEM: {q['system']}\nUSER:\n{q['user']}")
        print("BUILD_ITEMS_DRY_RUN_OK: nothing written, nothing sent")
        return

    req_path, key_path = out / "explain" / "requests" / f"{BATCH}.jsonl", out / "keys" / f"{BATCH}.jsonl"
    assert not req_path.exists() and not key_path.exists(), f"{out}: a request set is already there; remove it to rebuild"
    order = sorted(range(n), key=lambda i: reqs[i]["id"])
    for path, rs in ((req_path, [reqs[i] for i in order]), (key_path, [keys[i] for i in order])):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rs), encoding="utf-8")
    man = {"batch": BATCH, "n_requests": n, "counts": cnt, "real_by_family": by_fam, "available": avail, "n_control": a.n_control,
           "question": JI.COH_QUESTION, "system": JI.COH_SYSTEM, "format_line": JI.COH_FORMAT, "schema": JI.COH_SCHEMA, "max_tokens": JI.MAX_TOKENS,
           "window": {"before": 64, "after": 16}, "seed": SEED, "floors_mode": a.floors, "floors": floors, "lines": ln,
           "bank": {"path": str(bank["out"]), "metrics_sha256": sha256(bank["out"] / "metrics.json"), "families_sha256": sha256(bank["out"] / "families.json"),
                    "flags_sha256": sha256(bank["out"] / "contexts" / "flags.npz"), "t": m["t"], "revision": m["revision"]},
           "stats": str(a.stats), "settings": {"path": JI.rel(a.settings), "sha256": sha256(a.settings), "model": model, "effort": settings["effort"],
                                                "temperature": temp},
           "requests": {"path": str(req_path), "sha256": sha256(req_path)}, "keys": {"path": str(key_path), "sha256": sha256(key_path)},
           "estimate": est, "spec": "studies/mechanics/SPEC_mechanics.md §2 (the reader)", "script_sha256": sha256(__file__),
           "imports": {"studies/reuse/scripts/judge_items.py": sha256(JI.__file__), "infra/pg/neurons_llm.py": sha256(REPO / "infra/pg/neurons_llm.py")},
           "rules": __doc__.split("Real sets", 1)[1].split("Ids:", 1)[0].strip()}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {req_path} and {key_path} (by id); manifest {out / 'manifest.json'}")
    print(f"submit (the analyst, not this script): python -m infra.pg.neurons_llm run-batch --explain {out / 'explain'} --batches {BATCH} "
          f"--settings {JI.rel(a.settings)}; then collect-batch --explain {out / 'explain'}")
    print("BUILD_ITEMS_OK", n)


if __name__ == "__main__":
    main()
