"""J1's T_15 sample records, written offline from the banks: per depth tercile, the gate job scored most shared and least shared; the ceiling scored most and least; a planted pair scored most and least.

    <harvest venv python> studies/unite/scripts/t15_samples.py --items <j1_items.json> --t15 <dir> --pilot <pilot.json> --tokenizer <dir> --tokens <tokens.npy> --offsets <doc_offsets.npy> --out <jsonl>
"""
import argparse
import json
import pathlib

import numpy as np
from transformers import AutoTokenizer

from infra.pg import neurons_harvest as NH
from infra.pg import unite_stats as US


def ctx(z, rank, tokens, offsets, dec):
    i = int(np.flatnonzero(z["ranks"] == rank)[0])
    t = int(z["tok"][i])
    rec = {"rank": int(rank), "tok": t, **NH.context(tokens, offsets, t, dec), "a_terms": z["a_terms"][i].tolist(), "g": z["g"][i].tolist(), "u": z["u"][i].tolist(), "rise": z["rise"][i].tolist()}
    if "top_A" in z:
        rec["top_inputs"] = [{"layer": int(z["top_layer"][i, k]), "neuron": int(z["top_neuron"][i, k]), "A": float(z["top_A"][i, k]), "a": float(z["top_a"][i, k])} for k in range(5)]
    return rec


def main():
    ap = argparse.ArgumentParser()
    for x in ("items", "t15", "pilot", "tokenizer", "tokens", "offsets", "out"):
        ap.add_argument(f"--{x}", required=True)
    a = ap.parse_args()
    items, pilot = json.loads(pathlib.Path(a.items).read_text()), json.loads(pathlib.Path(a.pilot).read_text())
    tokens, offsets = np.load(a.tokens, mmap_mode="r"), np.load(a.offsets)
    dec = NH.decoder(AutoTokenizer.from_pretrained(a.tokenizer))
    d = pathlib.Path(a.t15) / "grams"
    jobs = {j["job"]: j for j in items["jobs"]}
    planted = json.loads((pathlib.Path(a.t15) / "planted_contexts.json").read_text())
    out = []

    def write(kind, tag, unit, J, O, row):
        z = dict(np.load(d / f"{unit}.npz"))
        out.append({"kind": kind, "scored": tag, "unit": unit, **{k: row[k] for k in ("T", "X", "WJ", "WO") if k in row}, "J_contexts": [ctx(z, r, tokens, offsets, dec) for r in J[:3]], "O_contexts": [ctx(z, r, tokens, offsets, dec) for r in O[:3]]})
    for ter in (0, 1, 2):
        rows = sorted((r for r in pilot["t15_job_rows"] if US.tercile(r["layer"]) == ter and np.isfinite(r["T"])), key=lambda r: r["T"])
        for r, tag in ((rows[-1], "scored most shared"), (rows[0], "scored least shared")):
            j = jobs[r["job"]]
            write("job", tag, j["pole"], j["ranks"], next(o for o in j["older"] if o["c"] == j["o_star"])["ranks"], r)
        rows = sorted((r for r in pilot["planted_rows"] if US.tercile(r["layer"]) == ter and np.isfinite(r["T_full"])), key=lambda r: r["T_full"])
        for r, tag in ((rows[-1], "scored most shared"), (rows[0], "scored least shared")):
            p = planted[r["unit"]]
            write("planted", tag, r["unit"], p["J"], p["O"], {"T": r["T_full"], "X": r["X"], "WJ": r["WJ"], "WO": r["WO"]})
    rows = sorted((r for r in pilot["ceiling_rows"] if np.isfinite(r["T"])), key=lambda r: r["T"])
    for r, tag in ((rows[-1], "scored most shared"), (rows[0], "scored least shared")):
        c = items["room_ceiling"][r["pole"]]
        write("ceiling", tag, r["pole"], c["sides"][0], c["sides"][1], r)
    pathlib.Path(a.out).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n")
    print("SAMPLES_OK", len(out), a.out)


if __name__ == "__main__":
    main()
