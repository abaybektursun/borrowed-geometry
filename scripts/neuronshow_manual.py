"""Control-plane helper. Bank a prediction BEFORE sending one manual request."""
import datetime
import json
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = ROOT / "studies/neuronshow/probes/2026-10-27_s2"
RENTAL = "neuronshow_manual_20261027_s4"


def run(name, question, prediction, request):
    BASE.mkdir(parents=True, exist_ok=True)
    req, res = BASE / f"{name}.request.json", BASE / f"{name}.response.json"
    assert not req.exists() and not res.exists(), f"already exists: {name}"
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (BASE / f"{name}.prediction.json").write_text(json.dumps({"utc": now, "question": question,
        "prediction": prediction, "request": request}, indent=2, ensure_ascii=False) + "\n")
    req.write_text(json.dumps(request, indent=2, ensure_ascii=False) + "\n")
    env = dict(os.environ)
    url = ROOT / "infra/vast/operations/probe_session_20261027/ssh_url.txt"
    if url.exists():
        env["PROBE_SSH"] = url.read_text().strip()
    p = subprocess.run(["python3", str(ROOT / "infra/vast/probe.py"), "--rental", RENTAL,
                        "send", str(req), "--timeout", "600"], capture_output=True, text=True, env=env)
    (BASE / f"{name}.transport.txt").write_text(p.stderr)
    if p.stdout:
        res.write_text(p.stdout)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert out["ok"], out
    view = dict(out["result"])
    if "samples" in view:
        view["samples"] = [{k: s[k] for k in ("text", "n_new_tokens", "stopped_eos", "bigram_ratio") if k in s}
                           for s in view["samples"]]
    if "layers" in view:
        view["layers"] = [{"layer": l["layer"], "clean": [(x["str"], round(x["p"], 4)) for x in l["top5_clean"][:2]],
                           "pushed": [(x["str"], round(x["p"], 4)) for x in l["top5_pushed"][:2]]} for l in view["layers"]]
    for k in ("promoted", "suppressed"):
        if k in view:
            view[k] = [x["str"] for x in view[k]]
    view.pop("banked_top20_attested", None)
    print(json.dumps({"name": name, "elapsed_s": out["elapsed_s"], "result": view}, ensure_ascii=False))
    return out
