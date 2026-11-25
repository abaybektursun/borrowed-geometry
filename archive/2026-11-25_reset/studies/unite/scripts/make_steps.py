"""Write the pipeline manifests of J1 and J4 under infra/aws_pg/steps/ for one items hash.

    python3 studies/unite/scripts/make_steps.py --sha12 <sha12> [--window 256|full]        # the window is given for J4, after freeze 2
"""
import argparse
import json
import pathlib

B = "s3://pg-lineage-769063704696"
CORPUS = f"{B}/results/neurons/w1/q4b/1/out/corpus/corpus"
GRID_STEPS = (0, 1000, 2000, 3000, 5000, 8000, 12000, 20000, 35000, 60000, 100000, 180000, 320000, 560000, 1000000, 1413814)
MOD = "infra.aws_pg.jobs.unite_route"
ROOT = pathlib.Path(__file__).resolve().parents[3] / "infra/aws_pg/steps"


def step(t: int, items: str, extra: str) -> dict:
    return {"name": f"t{t:02d}", "module": MOD, "args": f"--stage route --t T_{t} --revision stage1-step{GRID_STEPS[t]} --items {items} --corpus {CORPUS} {extra}".strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sha12", required=True)
    ap.add_argument("--window")
    ap.add_argument("--primary", default="direct", choices=["direct", "gradient"])
    a = ap.parse_args()
    d = f"{B}/results/unite/inputs/{a.sha12}"
    if a.window is None:
        j1 = [step(15, f"{d}/j1_items.json", "--scan --window-gate --noise")] + [step(t, f"{d}/j1_items.json", "--from-step /work/out/t15") for t in (13, 10, 7)]
        (ROOT / "unite_j1.json").write_text(json.dumps(j1, indent=1))
        return
    for name, ts in (("j4a", range(4, 11)), ("j4b", range(11, 14)), ("j4c", (14, 15))):
        # gradient primary: both Grams at one load. T_foreign is read at birth, and T_15 is a birth for 26 secondary jobs only, so that step skips the foreign backward passes.
        grad = lambda t: "" if a.primary == "direct" else " --also-grad" + ("" if t == 15 else " --grad-foreign")
        (ROOT / f"unite_{name}.json").write_text(json.dumps([step(t, f"{d}/{name}_items.json", f"--window {a.window}{grad(t)}") for t in ts], indent=1))


if __name__ == "__main__":
    main()
