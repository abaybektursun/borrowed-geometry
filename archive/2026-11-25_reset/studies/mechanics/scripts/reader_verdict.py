"""MECHANICS reader labels (studies/mechanics/SPEC_mechanics.md §2 the reader, §4 R5). Offline: the collected batch, the hidden keys, the manifest.

    python3 -I studies/mechanics/scripts/reader_verdict.py --reader <out>/reader [--failing-input labels_permuted]
        # reads <reader>/keys/mech-coherence.jsonl, <reader>/explain/responses/mech-coherence{,.declined}.jsonl and <reader>/manifest.json;
        # writes <reader>/labels.json (as collected) or <reader>/failing_input/labels_permuted.json

Labels: studies/reuse/scripts/judge_verdict.py's judge_labels (every key id answered or declined, else BATCH_INCOMPLETE); a declined set is not coherent.
Gate coh: at least 0.85 of the same_doc sets labelled coherent and 0.85 of the mixed sets labelled mixed, declines in the denominator
(judge_verdict.control_gate). Failing input: the answered labels permuted over the answered ids (judge_verdict.permuted, seed 0); the gate must fail.
labels.json carries the bank's families.json sha256 from the manifest, which verdict_mechanics.py's R5 asserts against the bank it reads.
Exit: 0 the gate passes; 4 it fails (R5 is cancelled); failing input: 4 when the gate fails as it must, 1 when it passes.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/reuse/scripts"))
import judge_verdict as JV  # noqa: E402

BATCH = "mech-coherence"
FAMILIES = ("induction", "position", "unexpected", "random")


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True)
    ap.add_argument("--failing-input", choices=("labels_permuted",), default=None)
    a = ap.parse_args()
    rd = pathlib.Path(a.reader)
    man = json.loads((rd / "manifest.json").read_text())
    key_path, explain = rd / "keys" / f"{BATCH}.jsonl", rd / "explain"
    assert sha256(key_path) == man["keys"]["sha256"], "the key file differs from the manifest's"
    keys = JV.read_jsonl(key_path)
    assert len(keys) == man["n_requests"] and len({k["id"] for k in keys}) == len(keys), (len(keys), man["n_requests"])
    answered, declined = JV.judge_labels(explain, keys, BATCH, JV.COH_LABELS)
    if a.failing_input:
        answered = JV.permuted(answered)
    lab = {k["id"]: answered.get(k["id"], "declined") for k in keys}
    gate = JV.control_gate(keys, lab, (("same_doc", "coherent"), ("mixed", "mixed")), lambda kind, n: n == man["n_control"])
    gate["rule"] = f"at least {JV.GATE_SHARE} of the same_doc sets labelled coherent and {JV.GATE_SHARE} of the mixed sets labelled mixed, declines in the denominator"
    real = [k for k in keys if k["kind"] == "real"]
    sets = [{"id": k["id"], "family": k["family"], "set_id": k["set_id"], "pole": k["pole"], "layer": k["layer"], "neuron": k["neuron"], "label": lab[k["id"]]}
            for k in real]
    by_fam = {f: dict(collections.Counter(s["label"] for s in sets if s["family"] == f)) for f in FAMILIES}
    resp = explain / "responses" / f"{BATCH}.jsonl"
    dec = explain / "responses" / f"{BATCH}.declined.jsonl"
    L = {"mode": "failing input: labels permuted over the answered ids, seed 0" if a.failing_input else "as collected",
         "bank_families_sha256": man["bank"]["families_sha256"], "bank": man["bank"]["path"], "floors_mode": man["floors_mode"], "gate_coh": gate, "sets": sets,
         "labels_by_family": by_fam, "n_declined_real": sum(s["label"] == "declined" for s in sets), "n_answered": len(answered), "n_declined": len(declined),
         "artifacts_sha256": {str(key_path): sha256(key_path), str(resp): sha256(resp), **({str(dec): sha256(dec)} if dec.exists() else {}),
                              str(rd / "manifest.json"): sha256(rd / "manifest.json")},
         "models": sorted({json.loads(x)["model"] for x in resp.read_text().splitlines() if x.strip()}), "script_sha256": sha256(__file__)}
    for kind in ("same_doc", "mixed"):
        g = gate[kind]
        print(f"GATE coh {kind}: {g['labelled_as_constructed']} of {g['n']} labelled {g['constructed']} ({g['declined']} declined), share {g['share']:.3f}"
              f" (line {JV.GATE_SHARE}) -> {'pass' if g['pass'] else 'FAIL'}")
    print(f"LABELS {L['mode']}; models {L['models']}; real sets by family {by_fam}; answered {len(answered)}, declined {len(declined)}")
    path = rd / "failing_input" / "labels_permuted.json" if a.failing_input else rd / "labels.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(L, indent=1) + "\n")
    if a.failing_input:
        code, why = (1, "the gate passed under permuted labels: it cannot fail") if gate["pass"] else (4, "gate coh failed under permuted labels, as it must")
    else:
        code, why = (0, "gate coh passes; R5 can read labels.json") if gate["pass"] else (4, "gate coh failed; R5 is cancelled")
    print(f"WROTE {path}\nEXIT {code}: {why}")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
