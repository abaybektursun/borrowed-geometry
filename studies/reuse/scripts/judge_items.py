"""REUSE amendment 2 judge items (studies/reuse/SPEC2.md §4, SPEC.md §12). Builds the request set for `neurons_llm.py run-batch`; sends nothing.

    <harvest venv python> studies/reuse/scripts/judge_items.py            # writes studies/reuse/results/amend2/judge/
    <harvest venv python> studies/reuse/scripts/judge_items.py --batch reuse2-judge-v2 --before 64 --after 16 --question v2 --out DIR
                                                                          # the exploratory token-role judge (JOURNAL "judge instrument v2")

Items, one request each, all blind in one batch:
  primary   the 150 primary pairs: J's contexts (capped at 12 by rank) against O*'s (capped at 12).
  planted   30 planted-pair sides, unrelated by construction: per tercile, the first 10 pairs by unit id; side J against side O (12 each).
  ceiling   30 ceiling-split sides, related by construction: the primary jobs' distinct own ceiling splits whose two sides (capped at 12) both hold
            at least 6 contexts (the primary set's floor), per tercile the first 10 by split key; side 1 against side 2.
Order: one rng, seed 0: a permutation numbers the ids (judge:<batch prefix>:<6 digits>), so an id does not tell its kind; one coin per item (canonical order:
primary in item order, planted, ceiling) puts either set first as Record A. The answer key is written apart from the requests.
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
W4_WINDOW = (256, 16)               # tokens before and after the marked token in W4's clusterer lines
CAP, MIN_SIDE, PER_TERCILE, SEED = 12, 6, 10, 0
MAX_TOKENS = 8000                  # neurons_explain.MAX_TOKENS["judge"]
W4_LINE = re.compile(r"^#(\d+) \([^)]*\) \| (.*)$")
# token estimate: characters per input token measured on Sonnet 5.5 usage logs of W4-format passages (C4 clusterer at high, C2 judge:
# interp_research-anthropic-direct/bank/w6/o7_gate_api_sonnet55{,_clusterer_high}/explain/responses/*.usage.jsonl: 2.58 and 2.54);
# output tokens per call at effort high: the C4 clusterer's mean 830 (expected) and a high case of 3,000.
CHARS_PER_TOKEN, OUT_EXPECTED, OUT_HIGH = 2.54, 830, 3000
PRICE_IN, PRICE_OUT = 1.0, 5.0     # $ per M tokens, Sonnet 5.5 Message Batches (50% off); no cache read is counted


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(REPO / "studies/reuse/inputs/primary_items.json"))
    ap.add_argument("--setting", default=str(REPO / "studies/reuse/inputs/setting_items.json"))
    ap.add_argument("--w4", default="/Users/abaybektursun/projects/interp_research-neurons-explain/bank/w4/o7_s_v2/explain")
    ap.add_argument("--corpus", default="/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus")
    ap.add_argument("--settings", default=str(REPO / "infra/pg/settings/anthropic_sonnet55_high.json"))
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/amend2/judge"))
    ap.add_argument("--batch", default="reuse2-judge")
    ap.add_argument("--before", type=int, default=W4_WINDOW[0])
    ap.add_argument("--after", type=int, default=W4_WINDOW[1])
    ap.add_argument("--question", choices=sorted(QUESTIONS), default="v1")
    a = ap.parse_args()
    out, question, check_w4 = pathlib.Path(a.out), QUESTIONS[a.question], (a.before, a.after) == W4_WINDOW
    req_path, key_path = out / "explain" / "requests" / f"{a.batch}.jsonl", out / "keys" / f"{a.batch}.jsonl"
    assert not req_path.exists() and not key_path.exists(), f"{out}: a request set is already there; remove it to rebuild"
    items, setting, settings = (json.loads(pathlib.Path(p).read_text()) for p in (a.items, a.setting, a.settings))
    assert settings["backend"] == "anthropic" and settings["effort"] == "high", (a.settings, settings["backend"], settings["effort"])

    # ------------------------------------------------------------------------ items, canonical order
    rows = []
    for j in items["jobs"]:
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
    for t in (0, 1, 2):
        ok = sorted(k for k, j in splits.items() if j["tercile"] == t and min(len(s[:CAP]) for s in j["ceiling"]["sides_tok"]) >= MIN_SIDE)
        assert len(ok) >= PER_TERCILE, (t, len(ok))
        for k in ok[:PER_TERCILE]:
            c = splits[k]["ceiling"]
            rows.append({"kind": "ceiling", "source": k, "pole": splits[k]["pole"], "tercile": t, "constructed": "related",
                         "sets": {"side1": list(zip(c["sides_tok"][0][:CAP], c["sides_ranks"][0][:CAP])),
                                  "side2": list(zip(c["sides_tok"][1][:CAP], c["sides_ranks"][1][:CAP]))}})
    n = len(rows)
    cnt = collections.Counter(r["kind"] for r in rows)
    assert (cnt["primary"], cnt["planted"], cnt["ceiling"]) == (len(items["jobs"]), 3 * PER_TERCILE, 3 * PER_TERCILE), cnt

    # ------------------------------------------------------------------------ text: rendered, and checked against W4's clusterer lines (256/16 only)
    corpus = Corpus(pathlib.Path(a.corpus), a.before, a.after)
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
    first = rng.integers(0, 2, n)
    reqs, keys = [], []
    for i, r in enumerate(rows):
        names = list(r["sets"])
        order = names if first[i] == 0 else names[::-1]
        rid = f"judge:{a.batch.split('-')[0]}:{number[i]:06d}"
        reqs.append(make_request(rid, "judge", settings["models"]["judge"], settings["temperature"], MAX_TOKENS, SYSTEM,
                                 user_text(question, r["text"][order[0]], r["text"][order[1]]), SCHEMA))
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
           "input_tokens_per_request_max": float(tin.max()), "output_tokens_per_request_expected": OUT_EXPECTED, "output_tokens_per_request_high": OUT_HIGH,
           "dollars_expected": float(tin.sum() / 1e6 * PRICE_IN + n * OUT_EXPECTED / 1e6 * PRICE_OUT),
           "dollars_high": float(tin.sum() / 1e6 * PRICE_IN + n * OUT_HIGH / 1e6 * PRICE_OUT),
           "dollars_ceiling_max_tokens": float(tin.sum() / 1e6 * PRICE_IN + n * MAX_TOKENS / 1e6 * PRICE_OUT),
           "prices": f"${PRICE_IN} / ${PRICE_OUT} per M input / output tokens (Sonnet 5.5 Batch); input counted uncached: the shared prefix before "
                     "'Record A:' is under the cacheable minimum"}
    man = {"batch": a.batch, "n_requests": n, "counts": dict(cnt), "counts_by_tercile": {k: dict(collections.Counter(r["tercile"] for r in rows if r["kind"] == k)) for k in cnt},
           "question_version": a.question, "question": question, "window": {"before": a.before, "after": a.after}, "system": SYSTEM, "format_line": FORMAT, "schema": SCHEMA, "max_tokens": MAX_TOKENS, "seed": SEED,
           "rules": {"planted": f"per tercile the first {PER_TERCILE} pairs by unit id; side J against side O, {CAP} contexts each",
                     "ceiling": f"the primary jobs' distinct own ceiling splits with both sides (capped at {CAP}) >= {MIN_SIDE} contexts; per tercile the first "
                                f"{PER_TERCILE} by split key; side 1 against side 2",
                     "primary": f"J (first {CAP} by rank) against O* (first {CAP} by rank)",
                     "order": "rng seed 0: permutation -> id numbers; then one integer in {0, 1} per item in canonical order (primary, planted, ceiling) -> which set is Record A"},
           "text": {"render": f"neurons_explain.render(before={a.before}, after={a.after}) + marked(): ⟦ ⟧ around the token, ↵ for a line break",
                    "checked_against_w4_clusterer_lines": checked, "w4": a.w4, "corpus": a.corpus, "corpus_sha256": corpus.sha},
           "settings": {"path": rel(a.settings), "sha256": sha256(a.settings), "model": settings["models"]["judge"],
                        "effort": settings["effort"], "temperature": settings["temperature"]},
           "items_sha256": sha256(a.items), "setting_sha256": sha256(a.setting),
           "requests": {"path": rel(req_path), "sha256": sha256(req_path)}, "keys": {"path": rel(key_path), "sha256": sha256(key_path)},
           "estimate": est,
           "samples": {k: {"id": reqs[i]["id"], "user_head": reqs[i]["user"][:600]} for k in cnt for i in [next(i for i, r in enumerate(rows) if r["kind"] == k)]}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    w4_note = f"{n_checked} primary and ceiling contexts equal W4's clusterer lines" if check_w4 else f"W4 clusterer-line check {checked}"
    print(f"{n} requests ({dict(cnt)}), by tercile {man['counts_by_tercile']}; {w4_note}")
    print(f"input {est['input_tokens_total']:,} tokens ({est['input_tokens_per_request_mean']:.0f} mean, {est['input_tokens_per_request_max']:.0f} max per request, "
          f"{CHARS_PER_TOKEN} chars/token); output {OUT_EXPECTED} expected / {OUT_HIGH} high per request; ${est['dollars_expected']:.2f} expected, "
          f"${est['dollars_high']:.2f} high, ${est['dollars_ceiling_max_tokens']:.2f} if every reply used max_tokens {MAX_TOKENS}")
    print("JUDGE_ITEMS_OK", rel(req_path))


if __name__ == "__main__":
    main()
