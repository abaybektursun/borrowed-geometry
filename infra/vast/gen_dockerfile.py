#!/usr/bin/env python3
"""Emit a Dockerfile baking deps, model weights, and repo code.

Weights ride docker layers because vast bills GPU time only in `running`;
the image pull happens in unbilled `loading`. One COPY per large file keeps
every layer under registry caps and lets the host pull layers in parallel.
Layer order: deps -> weights (stable) -> code (volatile) so a code fix only
rebuilds the last, tiny layer.
"""
import argparse
import os

BIG = 1 << 30  # files >= 1 GiB get their own layer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="base image (digest-pinned)")
    p.add_argument("--models-dir", required=True,
                   help="dir INSIDE the build context holding models/<name>/...")
    p.add_argument("--code-tar", required=True,
                   help="repo tar.gz INSIDE the build context (ADD auto-extracts)")
    p.add_argument("--pip", default="transformers accelerate safetensors awscli "
                                    "vastai boto3 numpy sentencepiece",
                   help="pip packages baked into the image")
    p.add_argument("--pip-extra", default="",
                   help="extra pip args line, e.g. CPU torch for rehearsal")
    args = p.parse_args()

    lines = [f"FROM {args.base}",
             # PEP-668: official pytorch images mark their env externally
             # managed; inside the image there is no distro ownership to
             # protect, so the override is safe (D10)
             "ENV PIP_BREAK_SYSTEM_PACKAGES=1"]
    if args.pip_extra:
        lines.append(f"RUN pip install --no-cache-dir {args.pip_extra}")
    lines.append(f"RUN pip install --no-cache-dir {args.pip}")

    root = args.models_dir
    for model in sorted(os.listdir(root)):
        mdir = os.path.join(root, model)
        if not os.path.isdir(mdir):
            continue
        small = []
        for dirpath, _, files in os.walk(mdir):
            for f in sorted(files):
                fp = os.path.join(dirpath, f)
                rel = os.path.relpath(fp, root)
                if os.path.getsize(fp) >= BIG:
                    lines.append(f"COPY {root}/{rel} /models/{rel}")
                else:
                    small.append(rel)
        # small files (configs, tokenizer): one layer each; counts stay far
        # below docker's layer cap even at the 72B rung (~37 shards + ~10 small)
        for rel in small:
            lines.append(f"COPY {root}/{rel} /models/{rel}")

    # HF-cache bake (V2 path): one layer, internal symlinks preserved;
    # blobs for PG1+gemma total ~17GB, under registry layer caps
    if os.path.isdir(os.path.join(os.path.dirname(args.models_dir) or ".", "hf_home")):
        lines.append("COPY hf_home /hf_home")
        lines.append("ENV HF_HOME=/hf_home")
    lines.append(f"ADD {args.code_tar} /app/")
    # provenance stamp lands AFTER the code tar so it wins the layer overlay
    if os.path.exists(os.path.join(os.path.dirname(args.models_dir) or ".",
                                   "provenance.tar.gz")):
        lines.append("ADD provenance.tar.gz /app/")
    lines.append("RUN pip freeze > /app/pip_freeze.txt")
    lines.append("ENV PYTHONPATH=/app HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
                 "HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1")
    lines.append("WORKDIR /app")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
