"""Build the BYTEGRAFT venv on an L40S, prove Bolmo runs in it, and upload it.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_bake --budget-min 60 --type g6e.2xlarge \
        --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \
        --s3-prefix results/bytegraft/bake/1

Writes metrics.json after each step. A failed step raises. The tarball is uploaded only after every check passes.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

VENV = "/opt/pg/venv-bg"
TARBALL = "s3://pg-lineage-769063704696/bake/bytegraft-venv-v2.tgz"
HEADERS = (f"cd /opt/pg/repo && {sys.executable} -c "   # Triton compiles cuda_utils.c against Python.h; apt_install frees the dpkg lock
           "'from infra.pg.bytegraft_venv import apt_install; apt_install(\"python3.12-dev\")'")
OLMES = "git+https://github.com/bminixhofer/olmes@b501f11170b8dff82ce96761be05d16fdf87b993"
PKGS = ["transformers==4.57.3", "xlstm==2.0.5", "mlstm-kernels==2.0.2", "numpy<2", "datasets>=3,<4", "lm_eval==0.4.3",
        "safetensors", "accelerate", "pandas==2.2.3", "pyarrow==19.0.1", "scipy==1.14.1", "scikit-learn==1.6.1", "optuna", "anthropic", "boto3",
        "sentencepiece", "protobuf", "tiktoken", "huggingface_hub", "sacremoses", "sentence_splitter", "zstandard",
        # what OLMES's task registry imports, found by bytegraft_deps at results/bytegraft/smoke/deps/4
        "httpx", "git+https://github.com/tatsu-lab/alpaca_eval.git@cd543a149df89434d8a54582c0151c0b945c3d20", "gradio-client", "tenacity",
        "tree-sitter==0.25.0", "tree-sitter-python", "litellm", "pytrec_eval"]

OLMES_CHECK = ("from infra.pg.bytegraft_fold import no_judges; no_judges(); from oe_eval.tasks.oe_eval_tasks import TASK_REGISTRY; "
               "from oe_eval.models.eleuther_huggingface_bolmo import HFLM_Bolmo_Verbose; print(len(TASK_REGISTRY))")

CHECK = r'''
import json, os, sys, time
os.environ["CUDA_HOME"] = "/opt/pg/venv-bg"   # xlstm's unused sLSTM extension reads it at import
import torch, transformers, xlstm, mlstm_kernels, triton, numpy, datasets, anthropic
out = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
       "numpy": numpy.__version__, "datasets": datasets.__version__, "triton": triton.__version__,
       "anthropic": anthropic.__version__, "cuda": torch.cuda.is_available(), "gpu": torch.cuda.get_device_name(0),
       "gpu_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)}
assert out["cuda"], "no GPU"
from infra.pg import bytegraft_models as M
prompt = ["Spell out the word \" zebra \". Answer: \""]
for key in ("final_1b", "stage1_1b"):
    t0 = time.time()
    m = M.load(key)
    tok = M.tokenizer_for(key, m)
    ids = tok(prompt, return_tensors="pt")["input_ids"].cuda()
    with torch.no_grad():
        t1 = time.time(); lg = m(ids).logits; t2 = time.time()
        gen = m.generate(ids, do_sample=False, max_new_tokens=24); t3 = time.time()
    assert lg.shape[-1] == 520 and torch.isfinite(lg).all()
    out[key] = {"load_s": round(t1 - t0, 1), "forward_s": round(t2 - t1, 4), "generate_s": round(t3 - t2, 3),
                "input_len": int(ids.shape[1]), "output_len": int(gen.shape[1]),
                "output_text": tok.decode(gen[0], skip_special_tokens=True)[-60:]}
    del m; torch.cuda.empty_cache()
m = M.load("token_1b")
tok = M.tokenizer_for("token_1b", m)
ids = tok(prompt, return_tensors="pt")["input_ids"].cuda()
with torch.no_grad():
    gen = m.generate(ids, do_sample=False, max_new_tokens=16)
out["token_1b"] = {"output_text": tok.decode(gen[0], skip_special_tokens=True)[-60:]}
print("BAKE_CHECK " + json.dumps(out), flush=True)
'''


def step(metrics, path, name, cmd, env=None):
    t0 = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)
    metrics[name] = {"seconds": round(time.time() - t0, 1), "rc": r.returncode}
    path.write_text(json.dumps(metrics, indent=1))
    print(r.stdout[-4000:], r.stderr[-6000:], flush=True)
    assert r.returncode == 0, f"step {name} exit {r.returncode}"
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "metrics.json"
    m = {"status": "running"}
    pip = f"{VENV}/bin/pip"
    step(m, path, "venv", f"/usr/bin/python3 -m venv {VENV} && {pip} install -q --upgrade pip")
    step(m, path, "headers", HEADERS)    # pytrec_eval builds against them too
    step(m, path, "torch", f"{pip} install -q 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128")
    quoted = " ".join(f"'{p}'" for p in PKGS)
    step(m, path, "pkgs", f"{pip} install -q {quoted}")
    step(m, path, "olmes", f"{pip} install -q --no-deps '{OLMES}'")
    freeze = step(m, path, "freeze", f"{pip} freeze")
    (out / "pip_freeze.txt").write_text(freeze)
    (out / "check.py").write_text(CHECK)
    text = step(m, path, "check", f"{VENV}/bin/python {out}/check.py")
    m["check"] = json.loads(text.split("BAKE_CHECK ")[1].splitlines()[0])
    m["imports_olmes"] = step(m, path, "olmes_import", f"cd /opt/pg/repo && {VENV}/bin/python -c '{OLMES_CHECK}'").strip()
    step(m, path, "tar", f"tar czf /work/bytegraft-venv.tgz -C /opt/pg venv-bg && aws s3 cp /work/bytegraft-venv.tgz {TARBALL} --region us-east-1")
    m["status"] = "ok"
    path.write_text(json.dumps(m, indent=1))
    print("BYTEGRAFT_BAKE_OK", flush=True)


if __name__ == "__main__":
    main()
