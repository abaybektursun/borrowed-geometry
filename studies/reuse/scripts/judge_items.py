"""REUSE judge items: amendment 2 (studies/reuse/SPEC2.md §4, SPEC.md §12) and SPEC3 Phase 0 (studies/reuse/SPEC3_phase0.md §3). Builds the
request set for `neurons_llm.py run-batch`; sends nothing.

    <harvest venv python> studies/reuse/scripts/judge_items.py            # writes studies/reuse/results/amend2/judge/
    <harvest venv python> studies/reuse/scripts/judge_items.py --batch reuse2-judge-v2 --before 64 --after 16 --question v2 --out DIR
                                                                          # the exploratory token-role judge (JOURNAL "judge instrument v2")
    <harvest venv python> studies/reuse/scripts/judge_items.py --mode coherence
                                                                          # SPEC3 Stage 1: batch reuse3-coherence, 64/16, writes results/phase0/coherence/
    <harvest venv python> studies/reuse/scripts/judge_items.py --mode relatedness --coherent-from studies/reuse/results/phase0/verdict_coherence.json
                                                                          # SPEC3 Stage 2: batch reuse3-relatedness, v2 question, 64/16, writes results/phase0/relatedness/

--mode pair (the default; amendment 2, v1 and v2), items, one request each, all blind in one batch:
  primary   the 150 primary pairs: J's contexts (capped at 12 by rank) against O*'s (capped at 12).
  planted   30 planted-pair sides, unrelated by construction: per tercile, the first 10 pairs by unit id; side J against side O (12 each).
  ceiling   30 ceiling-split sides, related by construction: the primary jobs' distinct own ceiling splits whose two sides (capped at 12) both hold
            at least 6 contexts (the primary set's floor), per tercile the first 10 by split key; side 1 against side 2.
Order: one rng, seed 0: a permutation numbers the ids (judge:<batch prefix>:<6 digits>), so an id does not tell its kind; one coin per item (canonical order:
primary in item order, planted, ceiling) puts either set first as Record A. The answer key is written apart from the requests.
--mode coherence (SPEC3 Stage 1), one set per request, the coherence question, ids judge:reuse3c:<6 digits>:
  ceiling_half  both sides of each of the primary jobs' 129 distinct own ceiling splits, each side capped at 12 by rank (258 sets).
  J             each primary job's J contexts, capped at 12 by rank (150 sets, 6 to 12 passages).
  same_token    coherent by construction: from the primary jobs' J and O* contexts (the items' lists), a job whose marked token is one token id in at
                least 6 passages gives one set of those passages (cap 12, rank order); 30 drawn with seed 0, at most one per pole, the per-tercile
                quotas as even as the candidate poles allow.
  mixed         mixed by construction: per tercile the first 10 planted pairs by unit id; the first 6 passages by rank of side J and of side O, the 12
                permuted within the set with seed 0.
  Order: one rng, seed 0, draws the same-token sets and then permutes each mixed set; a second rng, seed 0, numbers the ids. The key is written apart.
--mode relatedness (SPEC3 Stage 2), the v2 question, ids judge:reuse3r:<6 digits>: as pair mode, except primary keeps only the pairs whose J set and
  both O* halves are labelled coherent in --coherent-from, and ceiling is up to 30 splits of O* jobs with both halves coherent, drawn with seed 0
  (no side floor).
Passage text: W4's clusterer text (neurons_explain.render and marked, interp_research-neurons-explain/infra/pg/neurons_explain.py): up to 256 tokens
before the marked token and 16 after (--before, --after), inside its document, the token marked ⟦ ⟧, a line break shown as ↵. It is rendered here
from the local corpus copy (tokens.npy checked against its manifest's sha256) and, at the 256/16 window only, every primary and ceiling context must
equal W4's clusterer request line for the same pole and rank, character for character (the planted neurons are not W4 poles, so their text has no
W4 line to check against). At any other window there is no W4 line to compare, and the manifest says so.
Question: --question v1 (SPEC2 §4, topic) or v2 (token role, exploratory); the rest of the request is the same for both.
Settings: model and temperature for the role judge from infra/pg/settings/anthropic_sonnet55_high.json (effort high, SPEC2 §4).
"""
import argparse
import collections
import hashlib
import json
import pathlib
import re
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from infra.pg.neurons_llm import make_request  # noqa: E402

QUESTIONS = {
    "v1": "Are these two sets of passages about the same kind of thing? Answer related or unrelated and one sentence why.",
    "v2": "In every passage one token is marked. Do the marked tokens of Record A and the marked tokens of Record B play the same role? Judge the "
          "marked tokens themselves and their immediate use: the same kind of word or symbol, in the same kind of position, doing the same kind of work. "
          "Ignore what the passages are about. Answer related or unrelated and one sentence why.",
}
SYSTEM = "You read two sets of text passages and answer one question about them."
FORMAT = "In every passage one token is marked ⟦like this⟧, and ↵ stands for a line break. The first set is Record A, the second Record B."
SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": ["related", "unrelated"]}, "why": {"type": "string"}},
          "required": ["label", "why"], "additionalProperties": False}
# SPEC3 Stage 1: the question verbatim from SPEC3_phase0.md §3 (asserted below); one set, given as the judge role's single "Record A:" block
COH_QUESTION = ("Here is one set of passages, each with one marked token. Do the marked tokens play one kind of role across the set (the same kind of "
                "word or symbol, in the same kind of position, doing the same kind of work)? Ignore what the passages are about. Answer coherent or "
                "mixed and one sentence why.")
COH_SYSTEM = "You read one set of text passages and answer one question about it."
COH_FORMAT = "In every passage one token is marked ⟦like this⟧, and ↵ stands for a line break. The set is Record A."
COH_SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": ["coherent", "mixed"]}, "why": {"type": "string"}},
              "required": ["label", "why"], "additionalProperties": False}
W4_WINDOW = (256, 16)               # tokens before and after the marked token in W4's clusterer lines
CAP, MIN_SIDE, PER_TERCILE, SEED = 12, 6, 10, 0
N_CONTROL, N_MIXED_SIDE = 30, 6     # SPEC3 §3: 30 sets per control group; a mixed set is 6 passages of each side
MAX_TOKENS = 8000                  # neurons_explain.MAX_TOKENS["judge"]
W4_LINE = re.compile(r"^#(\d+) \([^)]*\) \| (.*)$")
# token estimate: characters per input token measured on Sonnet 5.5 usage logs of W4-format passages (C4 clusterer at high, C2 judge:
# interp_research-anthropic-direct/bank/w6/o7_gate_api_sonnet55{,_clusterer_high}/explain/responses/*.usage.jsonl: 2.58 and 2.54);
# output tokens per call at effort high: the C4 clusterer's mean 830 (expected) and a high case of 3,000.
CHARS_PER_TOKEN, OUT_EXPECTED, OUT_HIGH = 2.54, 830, 3000
OUT_EXPECTED_V2 = 190              # SPEC3 modes: the v2 judge batch's measured output, 39,661 tokens over 210 calls (JOURNAL 17:31 CST)
PRICE_IN, PRICE_OUT = 1.0, 5.0     # $ per M tokens, Sonnet 5.5 Message Batches (50% off); no cache read is counted
MODES = {  # mode -> batch, window, question, out, id prefix (None: the batch name up to its first "-")
    "pair": ("reuse2-judge", W4_WINDOW, "v1", "studies/reuse/results/amend2/judge", None),
    "coherence": ("reuse3-coherence", (64, 16), None, "studies/reuse/results/phase0/coherence", "reuse3c"),
    "relatedness": ("reuse3-relatedness", (64, 16), "v2", "studies/reuse/results/phase0/relatedness", "reuse3r"),
}


def rel(p) -> str:
    p = pathlib.Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def one_line(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", "↵")


class Corpus:
    """neurons_explain.render on the local corpus copy, and its `marked` string."""

    def __init__(self, corpus_dir: pathlib.Path, before: int, after: int, tokname: str = "olmo3"):
        from transformers import AutoTokenizer
        self.before, self.after = before, after
        man = json.loads((corpus_dir / "manifest.json").read_text())
        base = corpus_dir / "tok" / tokname
        got = sha256(base / "tokens.npy")
        want = man["tokenizers"][tokname]["sha256_of_tokens_npy"]
        assert got == want, (base / "tokens.npy", got, want, "tokens.npy differs from its manifest")
        self.tokens, self.offsets = np.load(base / "tokens.npy", mmap_mode="r"), np.load(base / "doc_offsets.npy")
        self.tok = AutoTokenizer.from_pretrained(str(base / "tokenizer"))
        self.sha = {"manifest.json": sha256(corpus_dir / "manifest.json"), "tokens.npy": got}

    def marked(self, t: int) -> str:
        doc = int(np.searchsorted(self.offsets, t, side="right") - 1)
        start, end = int(self.offsets[doc]), int(self.offsets[doc + 1])
        assert start <= t < end, f"token {t} outside the corpus"
        lo, hi = max(start, t - self.before), min(end, t + 1 + self.after)
        dec = lambda a, b: self.tok.decode([int(x) for x in self.tokens[a:b]])
        return one_line(dec(lo, t)) + "⟦" + one_line(dec(t, t + 1)) + "⟧" + one_line(dec(t + 1, hi))


def w4_lines(explain: pathlib.Path, poles: set) -> dict:
    """{(pole, rank): marked text} from W4's clusterer requests, sample 0, for `poles`."""
    pole_of = {}
    for line in open(explain / "plans" / "w4c-clusterer.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["sample"] == 0:
            pole_of[r["id"]] = r["pole"]
    out = {}
    for line in open(explain / "requests" / "w4c-clusterer-s0.jsonl", encoding="utf-8"):
        r = json.loads(line)
        p = pole_of[r["id"]]
        if p not in poles:
            continue
        for x in r["user"].split("\n"):
            m = W4_LINE.match(x)
            if m:
                assert (p, int(m.group(1))) not in out, (p, m.group(1))
                out[(p, int(m.group(1)))] = m.group(2)
    assert poles <= {p for p, _ in out}, sorted(poles - {p for p, _ in out})[:5]
    return out


def user_text(question: str, a: list, b: list) -> str:
    bullets = lambda xs: "\n".join(f"- {x}" for x in xs)
    return f"{question}\n{FORMAT}\n\nRecord A:\n{bullets(a)}\n\nRecord B:\n{bullets(b)}\n"


def coh_user_text(question: str, xs: list) -> str:
    bullets = "\n".join(f"- {x}" for x in xs)
    return f"{question}\n{COH_FORMAT}\n\nRecord A:\n{bullets}\n"


def coherence_rows(items: dict, setting: dict, corpus: Corpus) -> tuple[list, dict]:
    """SPEC3 Stage 1 sets in canonical order (ceiling halves, J, same-token, mixed), and the same-token draw's record."""
    rows, splits, jobs = [], {}, {}
    for j in items["jobs"]:
        assert j["J_ranks"] == sorted(j["J_ranks"]) and j["O_ranks"] == sorted(j["O_ranks"]), j["job"]
        splits.setdefault(f"{j['pole']}__c{j['ceiling']['c']}", j)
    for k, j in splits.items():
        c = j["ceiling"]
        for side in (1, 2):
            ctx = list(zip(c["sides_tok"][side - 1][:CAP], c["sides_ranks"][side - 1][:CAP]))
            rows.append({"kind": "ceiling_half", "source": k, "pole": j["pole"], "tercile": j["tercile"], "constructed": None,
                         "extra": {"split": k, "side": side}, "sets": {"set": ctx}})
    for j in items["jobs"]:
        ctx = list(zip(j["J_tok"][:CAP], j["J_ranks"][:CAP]))
        assert MIN_SIDE <= len(ctx) <= CAP, (j["job"], len(ctx))
        rows.append({"kind": "J", "source": j["job"], "pole": j["pole"], "tercile": j["tercile"], "constructed": None, "extra": {}, "sets": {"set": ctx}})

    # same-token sets: every distinct J and O* job of the primary items, its contexts as the items list them
    for j in items["jobs"]:
        for jid, ctx in ((j["job"], list(zip(j["J_tok"], j["J_ranks"]))), (f"{j['pole']}:c{j['o_star']}", list(zip(j["O_tok"], j["O_ranks"])))):
            assert jobs.setdefault(jid, (j["pole"], j["tercile"], ctx))[2] == ctx, (jid, "one job named with two context lists")
    cands = []
    for jid in sorted(jobs):
        pole, t, ctx = jobs[jid]
        ids = [int(corpus.tokens[x]) for x, _ in ctx]
        top, n_top = collections.Counter(ids).most_common(1)[0]
        if n_top >= MIN_SIDE:
            cands.append({"job": jid, "pole": pole, "tercile": t, "token_id": top, "ctx": [c for c, i in zip(ctx, ids) if i == top][:CAP]})
    poles = {t: len({c["pole"] for c in cands if c["tercile"] == t}) for t in (0, 1, 2)}
    quota = {t: 0 for t in (0, 1, 2)}
    while sum(quota.values()) < N_CONTROL:
        room = [t for t in (0, 1, 2) if quota[t] < poles[t]]
        assert room, (poles, f"fewer than {N_CONTROL} poles hold a same-token set")
        quota[min(room, key=lambda t: (quota[t], t))] += 1
    rng = np.random.default_rng(SEED)
    for t in (0, 1, 2):
        ct, used = [c for c in cands if c["tercile"] == t], set()
        for i in rng.permutation(len(ct)):
            if len(used) == quota[t]:
                break
            c = ct[i]
            if c["pole"] in used:
                continue
            used.add(c["pole"])
            rows.append({"kind": "same_token", "source": c["job"], "pole": c["pole"], "tercile": t, "constructed": "coherent",
                         "extra": {"token_id": c["token_id"], "token_string": one_line(corpus.tok.decode([c["token_id"]]))}, "sets": {"set": c["ctx"]}})
        assert len(used) == quota[t], (t, len(used), quota[t])

    # mixed sets: two neurons' sides of a planted pair, the same 30 units as the pair-mode planted controls
    for t in (0, 1, 2):
        for p in sorted((p for p in setting["planted"] if p["tercile"] == t), key=lambda p: p["unit"])[:PER_TERCILE]:
            ctx = [(x, None, "J") for x in p["J_tok"][:N_MIXED_SIDE]] + [(x, None, "O") for x in p["O_tok"][:N_MIXED_SIDE]]
            assert len(ctx) == 2 * N_MIXED_SIDE, p["unit"]
            ctx = [ctx[i] for i in rng.permutation(len(ctx))]
            rows.append({"kind": "mixed", "source": p["unit"], "pole": None, "tercile": t, "constructed": "mixed",
                         "extra": {"from_side": [s for _, _, s in ctx]}, "sets": {"set": [(x, r) for x, r, _ in ctx]}})
    info = {"candidates": len(cands), "candidates_by_tercile": dict(collections.Counter(c["tercile"] for c in cands)),
            "candidate_poles_by_tercile": poles, "drawn_by_tercile": quota,
            "rule": f"a job (the primary items' J and O* jobs, {len(jobs)} distinct, contexts as listed, capped at {CAP} by rank) whose marked token is one "
                    f"token id in at least {MIN_SIDE} passages gives one set of those passages (cap {CAP}, rank order; the most frequent id); per-tercile "
                    f"quotas as even as the candidate poles allow; per tercile one seed-{SEED} permutation of the candidates sorted by job id, a candidate "
                    "taken unless its pole is already taken"}
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=sorted(MODES), default="pair")
    ap.add_argument("--coherent-from", default=None, help="relatedness: Stage 1's verdict_coherence.json (judge_verdict.py --stage coherence)")
    ap.add_argument("--items", default=str(REPO / "studies/reuse/inputs/primary_items.json"))
    ap.add_argument("--setting", default=str(REPO / "studies/reuse/inputs/setting_items.json"))
    ap.add_argument("--w4", default="/Users/abaybektursun/projects/interp_research-neurons-explain/bank/w4/o7_s_v2/explain")
    ap.add_argument("--corpus", default="/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus")
    ap.add_argument("--settings", default=str(REPO / "infra/pg/settings/anthropic_sonnet55_high.json"))
    ap.add_argument("--out", default=None, help="default per mode: results/amend2/judge, results/phase0/coherence, results/phase0/relatedness")
    ap.add_argument("--batch", default=None, help="default per mode: reuse2-judge, reuse3-coherence, reuse3-relatedness")
    ap.add_argument("--before", type=int, default=None, help="default per mode: 256, 64, 64")
    ap.add_argument("--after", type=int, default=None, help="default 16")
    ap.add_argument("--question", choices=sorted(QUESTIONS), default=None, help="pair mode: default v1; fixed in the other modes")
    a = ap.parse_args()
    batch0, window0, question0, out0, prefix = MODES[a.mode]
    a.batch, a.out = a.batch or batch0, a.out or str(REPO / out0)
    a.before, a.after = (window0[0] if a.before is None else a.before), (window0[1] if a.after is None else a.after)
    assert a.mode == "pair" or a.question in (None, question0), (a.mode, a.question, "the question is fixed in this mode")
    a.question = a.question or question0
    assert (a.coherent_from is not None) == (a.mode == "relatedness"), "--coherent-from is the input of --mode relatedness and of no other mode"
    question = COH_QUESTION if a.mode == "coherence" else QUESTIONS[a.question]
    if a.mode == "coherence":
        assert f'Question, fixed: "{COH_QUESTION}"' in (REPO / "studies/reuse/SPEC3_phase0.md").read_text(), "the coherence question differs from SPEC3 §3"
    system, fmt, schema = (COH_SYSTEM, COH_FORMAT, COH_SCHEMA) if a.mode == "coherence" else (SYSTEM, FORMAT, SCHEMA)
    prefix = prefix or a.batch.split('-')[0]
    out_expected = OUT_EXPECTED if a.mode == "pair" else OUT_EXPECTED_V2
    out, check_w4 = pathlib.Path(a.out), (a.before, a.after) == W4_WINDOW
    req_path, key_path = out / "explain" / "requests" / f"{a.batch}.jsonl", out / "keys" / f"{a.batch}.jsonl"
    assert not req_path.exists() and not key_path.exists(), f"{out}: a request set is already there; remove it to rebuild"
    items, setting, settings = (json.loads(pathlib.Path(p).read_text()) for p in (a.items, a.setting, a.settings))
    assert settings["backend"] == "anthropic" and settings["effort"] == "high", (a.settings, settings["backend"], settings["effort"])
    corpus = Corpus(pathlib.Path(a.corpus), a.before, a.after)
    extra_man = {}

    # ------------------------------------------------------------------------ items, canonical order
    if a.mode == "coherence":
        rows, same_token = coherence_rows(items, setting, corpus)
        cnt = collections.Counter(r["kind"] for r in rows)
        n_splits = len({f"{j['pole']}__c{j['ceiling']['c']}" for j in items["jobs"]})
        assert dict(cnt) == {"ceiling_half": 2 * n_splits, "J": len(items["jobs"]), "same_token": N_CONTROL, "mixed": N_CONTROL}, (cnt, n_splits)
        extra_man["same_token"] = same_token
    else:
        coh_pair = coh_split = None
        if a.mode == "relatedness":
            coh = json.loads(pathlib.Path(a.coherent_from).read_text())
            assert coh["gate_coh"]["pass"], f"{a.coherent_from}: gate coh failed; Stage 2 runs only if it passes (SPEC3 §3)"
            assert not coh["mode"].startswith("failing input"), (a.coherent_from, coh["mode"], "a failing-input verdict is not Stage 2's input")
            coh_pair = {r["job"]: r["coherent_pair"] for r in coh["jobs"]}
            coh_split = {k: v["coherent"] for k, v in coh["splits"].items()}
            assert set(coh_pair) == {j["job"] for j in items["jobs"]}, "the coherence verdict's jobs differ from the primary items"
            assert set(coh_split) == {f"{j['pole']}__c{j['ceiling']['c']}" for j in items["jobs"]}, "the coherence verdict's splits differ from the items"
            assert all(r["split"] == f"{j['pole']}__c{j['ceiling']['c']}" for r, j in zip(coh["jobs"], items["jobs"])), "job order or split differs"
        rows = []
        for j in items["jobs"]:
            if coh_pair is None or coh_pair[j["job"]]:
                rows.append({"kind": "primary", "source": j["job"], "pole": j["pole"], "tercile": j["tercile"], "label_clusterer": j["label"],
                             "sets": {"J": list(zip(j["J_tok"][:CAP], j["J_ranks"][:CAP])), "O": list(zip(j["O_tok"][:CAP], j["O_ranks"][:CAP]))}})
        for t in (0, 1, 2):
            for p in sorted((p for p in setting["planted"] if p["tercile"] == t), key=lambda p: p["unit"])[:PER_TERCILE]:
                rows.append({"kind": "planted", "source": p["unit"], "pole": None, "tercile": t, "constructed": "unrelated",
                             "sets": {"J": [(x, None) for x in p["J_tok"][:CAP]], "O": [(x, None) for x in p["O_tok"][:CAP]]}})
        splits = {}
        for j in items["jobs"]:
            k = f"{j['pole']}__c{j['ceiling']['c']}"
            if k not in splits:
                splits[k] = j

        def ceiling_row(k):
            c = splits[k]["ceiling"]
            return {"kind": "ceiling", "source": k, "pole": splits[k]["pole"], "tercile": splits[k]["tercile"], "constructed": "related",
                    "sets": {"side1": list(zip(c["sides_tok"][0][:CAP], c["sides_ranks"][0][:CAP])),
                             "side2": list(zip(c["sides_tok"][1][:CAP], c["sides_ranks"][1][:CAP]))}}
        if coh_split is None:
            for t in (0, 1, 2):
                ok = sorted(k for k, j in splits.items() if j["tercile"] == t and min(len(s[:CAP]) for s in j["ceiling"]["sides_tok"]) >= MIN_SIDE)
                assert len(ok) >= PER_TERCILE, (t, len(ok))
                for k in ok[:PER_TERCILE]:
                    rows.append(ceiling_row(k))
            want = (len(items["jobs"]), 3 * PER_TERCILE, 3 * PER_TERCILE)
        else:
            cand = sorted(k for k in splits if coh_split[k])
            n_pairs = sum(coh_pair.values())
            assert cand and n_pairs, (len(cand), n_pairs, "no coherent O* job or no coherent pair: Stage 2 has nothing to read")
            for i in sorted(np.random.default_rng(SEED).choice(len(cand), min(N_CONTROL, len(cand)), replace=False)):
                rows.append(ceiling_row(cand[i]))
            want = (n_pairs, 3 * PER_TERCILE, min(N_CONTROL, len(cand)))
            extra_man.update(coherent_pairs=n_pairs, coherent_O_star_jobs=len(cand),
                             coherence_verdict={"path": rel(a.coherent_from), "sha256": sha256(a.coherent_from), "mode": coh["mode"]})
        cnt = collections.Counter(r["kind"] for r in rows)
        assert (cnt["primary"], cnt["planted"], cnt["ceiling"]) == want, (cnt, want)
    n = len(rows)

    # ------------------------------------------------------------------------ text: rendered, and checked against W4's clusterer lines (256/16 only)
    w4 = w4_lines(pathlib.Path(a.w4), {r["pole"] for r in rows if r["pole"]}) if check_w4 else None
    n_checked = 0
    for r in rows:
        r["text"] = {}
        for name, ctx in r["sets"].items():
            r["text"][name] = [corpus.marked(int(t)) for t, _ in ctx]
            if r["pole"] and check_w4:
                for (t, rank), x in zip(ctx, r["text"][name]):
                    assert x == w4[(r["pole"], int(rank))], (r["source"], name, rank, "rendered text differs from W4's clusterer line")
                    n_checked += 1
    checked = n_checked if check_w4 else f"not applicable (window {a.before}/{a.after})"

    # ------------------------------------------------------------------------ ids, record order, requests and keys
    rng = np.random.default_rng(SEED)
    number = rng.permutation(n)
    reqs, keys = [], []
    if a.mode == "coherence":
        for i, r in enumerate(rows):
            rid, ctx = f"judge:{prefix}:{number[i]:06d}", r["sets"]["set"]
            reqs.append(make_request(rid, "judge", settings["models"]["judge"], settings["temperature"], MAX_TOKENS, system,
                                     coh_user_text(question, r["text"]["set"]), schema))
            keys.append({"id": rid, "kind": r["kind"], "source": r["source"], "tercile": r["tercile"], "constructed": r["constructed"], "n": len(ctx),
                         "tok": [int(t) for t, _ in ctx], **r["extra"]})
    else:
        first = rng.integers(0, 2, n)
        for i, r in enumerate(rows):
            names = list(r["sets"])
            order = names if first[i] == 0 else names[::-1]
            rid = f"judge:{prefix}:{number[i]:06d}"
            reqs.append(make_request(rid, "judge", settings["models"]["judge"], settings["temperature"], MAX_TOKENS, system,
                                     user_text(question, r["text"][order[0]], r["text"][order[1]]), schema))
            keys.append({"id": rid, "kind": r["kind"], "source": r["source"], "tercile": r["tercile"], "record_A": order[0], "record_B": order[1],
                         "n_A": len(r["sets"][order[0]]), "n_B": len(r["sets"][order[1]]), "tok_A": [int(t) for t, _ in r["sets"][order[0]]],
                         "tok_B": [int(t) for t, _ in r["sets"][order[1]]], "label_clusterer": r.get("label_clusterer"), "constructed": r.get("constructed")})
    by_id = sorted(range(n), key=lambda i: reqs[i]["id"])
    for path, rs in ((req_path, [reqs[i] for i in by_id]), (key_path, [keys[i] for i in by_id])):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rs), encoding="utf-8")

    # ------------------------------------------------------------------------ manifest with the token and dollar estimate
    chars = np.array([len(q["system"]) + len(q["user"]) for q in reqs])
    tin = chars / CHARS_PER_TOKEN
    est = {"chars_per_token": CHARS_PER_TOKEN, "input_tokens_total": int(tin.sum()), "input_tokens_per_request_mean": float(tin.mean()),
           "input_tokens_per_request_max": float(tin.max()), "output_tokens_per_request_expected": out_expected, "output_tokens_per_request_high": OUT_HIGH,
           "dollars_expected": float(tin.sum() / 1e6 * PRICE_IN + n * out_expected / 1e6 * PRICE_OUT),
           "dollars_high": float(tin.sum() / 1e6 * PRICE_IN + n * OUT_HIGH / 1e6 * PRICE_OUT),
           "dollars_ceiling_max_tokens": float(tin.sum() / 1e6 * PRICE_IN + n * MAX_TOKENS / 1e6 * PRICE_OUT),
           "prices": f"${PRICE_IN} / ${PRICE_OUT} per M input / output tokens (Sonnet 5.5 Batch); input counted uncached: the shared prefix before "
                     "'Record A:' is under the cacheable minimum"}
    if a.mode == "pair":
        rules = {"planted": f"per tercile the first {PER_TERCILE} pairs by unit id; side J against side O, {CAP} contexts each",
                 "ceiling": f"the primary jobs' distinct own ceiling splits with both sides (capped at {CAP}) >= {MIN_SIDE} contexts; per tercile the first "
                            f"{PER_TERCILE} by split key; side 1 against side 2",
                 "primary": f"J (first {CAP} by rank) against O* (first {CAP} by rank)",
                 "order": "rng seed 0: permutation -> id numbers; then one integer in {0, 1} per item in canonical order (primary, planted, ceiling) -> which set is Record A"}
    elif a.mode == "coherence":
        rules = {"ceiling_half": f"both sides of each of the primary jobs' {n_splits} distinct own ceiling splits, each side capped at {CAP} by rank, one set per request",
                 "J": f"each primary job's J contexts, capped at {CAP} by rank",
                 "same_token": same_token["rule"],
                 "mixed": f"per tercile the first {PER_TERCILE} planted pairs by unit id: the first {N_MIXED_SIDE} passages by rank of side J and of side O, "
                          "the 12 permuted within the set by the draw rng after the same-token draw",
                 "order": f"draw rng seed {SEED}: the same-token draw, then one permutation per mixed set (canonical order); id rng seed {SEED}: permutation "
                          f"-> id numbers judge:{prefix}:<6 digits>; one set per request, so no Record order"}
    else:
        rules = {"primary": f"J (first {CAP} by rank) against O* (first {CAP} by rank), only the pairs whose J set and both O* halves are labelled coherent "
                            "in the coherence verdict",
                 "planted": f"per tercile the first {PER_TERCILE} pairs by unit id; side J against side O, {CAP} contexts each",
                 "ceiling": f"the ceiling splits of O* jobs with both halves labelled coherent: up to {N_CONTROL} drawn with rng seed {SEED} (choice "
                            f"without replacement over the split keys sorted), side 1 against side 2, sides capped at {CAP}, no side floor",
                 "order": "rng seed 0: permutation -> id numbers; then one integer in {0, 1} per item in canonical order (primary, planted, ceiling) -> which set is Record A"}
    man = {"batch": a.batch, "n_requests": n, "counts": dict(cnt), "counts_by_tercile": {k: dict(collections.Counter(r["tercile"] for r in rows if r["kind"] == k)) for k in cnt},
           "question_version": a.question or "coherence", "question": question, "window": {"before": a.before, "after": a.after}, "system": system, "format_line": fmt, "schema": schema, "max_tokens": MAX_TOKENS, "seed": SEED,
           "rules": rules,
           "text": {"render": f"neurons_explain.render(before={a.before}, after={a.after}) + marked(): ⟦ ⟧ around the token, ↵ for a line break",
                    "checked_against_w4_clusterer_lines": checked, "w4": a.w4, "corpus": a.corpus, "corpus_sha256": corpus.sha},
           "settings": {"path": rel(a.settings), "sha256": sha256(a.settings), "model": settings["models"]["judge"],
                        "effort": settings["effort"], "temperature": settings["temperature"]},
           "items_sha256": sha256(a.items), "setting_sha256": sha256(a.setting),
           "requests": {"path": rel(req_path), "sha256": sha256(req_path)}, "keys": {"path": rel(key_path), "sha256": sha256(key_path)},
           "estimate": est,
           "samples": {k: {"id": reqs[i]["id"], "user_head": reqs[i]["user"][:600]} for k in cnt for i in [next(i for i, r in enumerate(rows) if r["kind"] == k)]}}
    if a.mode != "pair":
        man.update(mode=a.mode, spec="studies/reuse/SPEC3_phase0.md §3", spec_sha256=sha256(REPO / "studies/reuse/SPEC3_phase0.md"), **extra_man)
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    w4_note = f"{n_checked} primary and ceiling contexts equal W4's clusterer lines" if check_w4 else f"W4 clusterer-line check {checked}"
    print(f"{n} requests ({dict(cnt)}), by tercile {man['counts_by_tercile']}; {w4_note}")
    if a.mode == "coherence":
        print(f"same-token candidates: {same_token['candidates']} sets (by tercile {same_token['candidates_by_tercile']}, distinct poles "
              f"{same_token['candidate_poles_by_tercile']}); drawn {same_token['drawn_by_tercile']}")
    if a.mode == "relatedness":
        print(f"coherent pairs {extra_man['coherent_pairs']}; coherent O* jobs {extra_man['coherent_O_star_jobs']}, ceiling controls drawn {cnt['ceiling']}; "
              f"from {extra_man['coherence_verdict']['path']}")
    print(f"input {est['input_tokens_total']:,} tokens ({est['input_tokens_per_request_mean']:.0f} mean, {est['input_tokens_per_request_max']:.0f} max per request, "
          f"{CHARS_PER_TOKEN} chars/token); output {out_expected} expected / {OUT_HIGH} high per request; ${est['dollars_expected']:.2f} expected, "
          f"${est['dollars_high']:.2f} high, ${est['dollars_ceiling_max_tokens']:.2f} if every reply used max_tokens {MAX_TOKENS}")
    print("JUDGE_ITEMS_OK", rel(req_path))


if __name__ == "__main__":
    main()
