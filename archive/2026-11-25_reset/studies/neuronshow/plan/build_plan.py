"""NEURONSHOW plan builder (laptop, no weights): python3 -I studies/neuronshow/plan/build_plan.py

Reads NEURONRW's committed records and banks and writes studies/neuronshow/plan/plan.json, the one file the job
(infra/aws_pg/jobs/neuronshow.py) and the scorer (infra/pg/neuronshow_score.py) read. Every input's sha256 is recorded.
- poles: the handoff's 14 neurons (both poles of G4 L07N10202) with signs from the miner files
  (studies/neuronshow/miner/); label = the NEURONRW re-explained label (results/reexplain_<M>.jsonl);
  top20 = the Arm 0 attested top 20 (bank/rw/arm0_<cell>/out/arm0/projections.jsonl -> top), null where none is
  banked (the job computes it); label_regex = written here from the label's own words (SPEC §6).
- decoys: the two Arm 2 distractors NEURONRW drew for the pole (plan/roles_<M>.json -> arm2 -> candidates); for a pole
  outside Arm 2, two ONE poles drawn by the same rule (make_plan.py lines 615-620) with default_rng([SEED, model_index,
  DECOY_PURPOSE]).
- rms: the Arm 0 rms.json values (residual RMS per layer; the dose unit).
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
RW = REPO / "studies/neuronrw"
BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research-neuronrw/bank/rw")
OUT = REPO / "studies/neuronshow/plan/plan.json"
SEED = 20261025
MODEL_INDEX = {"Q4B": 0, "G4": 1, "O7": 2}
DECOY_PURPOSE = 20
ARM0 = {"Q4B": "arm0_q4b/1", "G4": "arm0_g4/1", "O7": "arm0_o7/3"}
MODELS = {   # studies/neuronrw/SPEC.md §2.4, §9.4
    "Q4B": {"repo": "Qwen/Qwen3-4B-Base", "branch": None, "tokname": "qwen3",
            "revision_expected": "906bfd4b4dc7f14ee4320094d8b41684abff8539", "doses": [4, 8, 16, 32]},
    "G4": {"repo": "google/gemma-3-4b-pt", "branch": None, "tokname": "gemma3",
           "revision_expected": "cc012e0a6d0787b4adcc0fa2c4da74402494554d", "doses": [4, 8, 16]},
    "O7": {"repo": "allenai/Olmo-3-1025-7B", "branch": "stage1-step1413814", "tokname": "olmo3",
           "revision_expected": "373bad25002f1624757a73235c5ca844c6375c25", "doses": [4, 8, 16]},
}
# (model, pole, handoff number, group, label regex). Signs: miner files (BEST_Q4B_G4.md, BEST_O7_ARM1.md) and
# SHOWCASE.md; regexes use only words that appear in the pole's re-explained label (case-insensitive).
POLES = [
    ("G4", "L16N4652-", 1, "register", r"really that hard|how hard can it be|come on, people|couldn[’']t they just|\bhard\b|\bdifficult\b"),
    ("G4", "L18N3736-", 2, "register", r"in my opinion|in my view|in our view|in particular|\bI think\b"),
    ("G4", "L11N1220+", 3, "register", r"forward-looking|safe[- ]harbou?r|risk[- ]factor|disclaimer|press[- ]release|\bundue\b|"
                                       r"\breliance\b|\bassurance\b|\badversely\b|\binability\b"),
    ("Q4B", "L28N5262+", 4, "register", r"\bfail(ed|ing)\b|\bunable to\b|\bcouldn[’']t\b|\bcould not\b|\bbarely\b"),
    ("Q4B", "L34N2004-", 5, "register", r"\bsurprising\b|\bshocking\b|\bstunning\b|\bpromising\b|\bdevelopment\b|\bturn\b|"
                                        r"\bmove\b|\bsign\b|\bnews\b"),
    ("O7", "L26N929-", 6, "register", r"\b(oh|yeah|ah|okay)\b|\bI know\b"),
    ("G4", "L27N10083-", 7, "topic", r"\bwrit|\bwrote\b|overwrit|rewrit|écrit"),
    ("O7", "L30N6507-", 8, "topic", r"\bhealth|\bmedicine\b|\bmedical\b|\bhospital|\bnursing\b"),
    ("Q4B", "L09N1795+", 9, "topic", r"statistic|data[- ]analysis|cross-?tab|exploratory|confirmatory|factor analysis|descriptive"),
    ("Q4B", "L31N3418+", 10, "topic", r"\bpropert(y|ies)\b|real[- ]estate|\brental|\blandlord|\binvestment\b|\bcommercial\b"),
    ("G4", "L28N5924+", 11, "topic", r"\bindian?s?\b|\bpune\b|reserve bank of|\bbrics\b"),
    ("G4", "L07N10202-", 12, "readwrite", r"useeffect|componentwill|\breact\b|javascript|read also"),
    ("G4", "L07N10202+", 12, "readwrite", r"\bclass\b|\bcohorts?\b|\bbatch\b|\bgraduat|\bincoming\b|\binaugural\b|\bmba\b|\bastronaut"),
    ("O7", "L03N7540+", 13, "readwrite", r"assange|manafort|kavanaugh|poppins|trypanosoma|assyrian|nicaraguan|lamborghini|"
                                         r"ebola|giphy|openweathermap"),
    ("Q4B", "L09N9062+", 14, "readwrite", r"\b(keep|keeps|kept|keeping|keepers)\b|\bretain|\bdiscard|\bthrow(ing)? out\b|"
                                          r"\bdelet(e|ing)\b"),
]
DOSE_STORY = {"G4": "L28N5924+"}       # handoff neuron 11: target cells at every grid dose
PROMPTS = [   # handoff §3, verbatim
    {"id": "P1", "kind": "advice", "text": "Q: My friend just lost her job and feels terrible. What should I say to her?\nA:"},
    {"id": "P2", "kind": "explanation", "text": "Q: Why is the sky blue? Explain it to a ten-year-old.\nA:"},
    {"id": "P3", "kind": "how-to", "text": "Q: How do I cook rice on the stove?\nA:"},
    {"id": "P4", "kind": "email", "text": "Write a short email to my landlord saying the heater is broken.\n\nSubject:"},
    {"id": "P5", "kind": "story", "text": "Write the opening paragraph of a short story about a lighthouse keeper.\n\n"},
    {"id": "P6", "kind": "opinion", "text": "Q: Is it worth learning to play the piano as an adult?\nA:"},
]
SAMPLING = {"temperature": 0.7, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "max_new_tokens": 80,
            "max_rows": 160, "base_seed": SEED, "seed_rule": "torch.manual_seed(base_seed + 1000 * prompt_index + c) "
            "before the c-th generate call of prompt_index, c counted from 0 over the whole job (gate, dose, main)"}
RULES = {"n_samples": 20, "repeat_cut": 0.5, "gate_min_nonrep": 15, "gate_min_answer_form": 15, "answer_min_chars": 20,
         "copy_head_chars": 30, "dose_min_nonrep": 15, "dose_prompt": "P1", "control_norm_tol": 0.10,
         "control_purpose": 30, "cos_min": 0.95, "judge_k": 10, "judge_batch_max": 40}


def sha(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def jsonl(p) -> list:
    return [json.loads(x) for x in pathlib.Path(p).read_text().splitlines() if x.strip()]


def main():
    inputs, models = {}, {}
    for M, spec in MODELS.items():
        rx_path, roles_path = RW / f"results/reexplain_{M}.jsonl", RW / f"plan/roles_{M}.json"
        proj_path, rms_path = BANK / ARM0[M] / "out/arm0/projections.jsonl", BANK / ARM0[M] / "out/arm0/rms.json"
        for k, p in (("reexplain", rx_path), ("roles", roles_path), ("projections", proj_path), ("rms", rms_path)):
            inputs[f"{M}.{k}"] = {"path": str(p), "sha256": sha(p)}
        rms = json.loads(rms_path.read_text())
        assert rms["model_key"] == M
        models[M] = {**spec, "model_index": MODEL_INDEX[M], "n_layers": rms["n_layers"],
                     "rms": [x["rms"] for x in rms["layers"]],
                     "rms_source": f"s3://pg-lineage-769063704696/results/neurons/rw/{ARM0[M]}/out/arm0/rms.json",
                     "rms_sha256": sha(rms_path), "dose_story": DOSE_STORY.get(M)}
    poles = []
    for M, pole, num, group, regex in POLES:
        rx = {r["pole"]: r for r in jsonl(RW / f"results/reexplain_{M}.jsonl")}
        roles = json.loads((RW / f"plan/roles_{M}.json").read_text())
        proj = {r["pole"]: r for r in jsonl(BANK / ARM0[M] / "out/arm0/projections.jsonl")}
        a2 = {e["pole"]: e for e in roles["arm2"]}
        rows = roles["poles"]
        layer, neuron, sign = int(pole[1:3]), int(pole[4:-1]), 1 if pole[-1] == "+" else -1
        assert rows[pole]["layer"] == layer and rows[pole]["neuron"] == neuron and rows[pole]["sign"] == sign, pole
        if pole in a2:
            decoys = [q for q in a2[pole]["candidates"] if q != pole]
            src = "NEURONRW Arm 2 triple (plan/roles_%s.json -> arm2)" % M
        else:
            arm1 = {e["target"]: e for e in roles["arm1"]}
            matched = arm1[pole]["ctrl"] if pole in arm1 else None
            one = [q for q in roles["one"] if rows[q]["tercile"] == rows[pole]["tercile"] and q in rx]
            pool = [q for q in one if q != pole and q != matched and not (rows[q]["layer"] == layer and rows[q]["neuron"] == neuron)]
            g = np.random.default_rng([SEED, MODEL_INDEX[M], DECOY_PURPOSE])
            decoys = g.choice(pool, 2, replace=False).tolist()
            src = (f"drawn by NEURONRW's Arm 2 distractor rule: two ONE poles of tercile {rows[pole]['tercile']} with a "
                   f"re-explained label, never the pole, its matched partner ({matched}) or the other pole of its neuron; "
                   f"default_rng([{SEED}, {MODEL_INDEX[M]}, {DECOY_PURPOSE}]).choice(pool, 2, replace=False)")
        assert len(decoys) == 2 and pole not in decoys
        p = proj.get(pole)
        poles.append({
            "model_key": M, "pole": pole, "layer": layer, "neuron": neuron, "sign": sign, "handoff_number": num,
            "group": group, "role_neuronrw": rows[pole]["class"], "in_arm2": pole in a2,
            "label": rx[pole]["explanation"], "label_regex": regex,
            "top20": None if p is None else [{"id": t["id"], "str": t["str"]} for t in p["top"]],
            "top20_source": "job (full vocabulary, vocab_projection top_full)" if p is None
            else f"bank/rw/{ARM0[M]}/out/arm0/projections.jsonl -> top (attested vocabulary)",
            "top_full10_banked": None if p is None else [t["id"] for t in p["top_full"][:10]],
            "w_down_norm_banked": None if p is None else p["w_down_norm"],
            "decoys": [{"pole": q, "label": rx[q]["explanation"]} for q in decoys], "decoy_source": src})
    plan = {"schema": "neuronshow/plan/v1", "seed": SEED, "models": models, "poles": poles, "prompts": PROMPTS,
            "sampling": SAMPLING, "rules": RULES, "known": {
                "model_key": "Q4B", "arm0_plan": "studies/neuronrw/plan/arm0_Q4B.json",
                "arm0_plan_sha256": sha(RW / "plan/arm0_Q4B.json"), "arm2_plan": "studies/neuronrw/plan/arm2_Q4B.json",
                "arm2_plan_sha256": sha(RW / "plan/arm2_Q4B.json"),
                "corpus": "s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus",
                "own_clean_nll_mean": 1.3216137015563436, "own_dnll_mean": 0.3082006178121082},
            "inputs": inputs}
    OUT.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n")
    print(OUT, sha(OUT))


if __name__ == "__main__":
    main()
