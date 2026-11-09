"""Fit rates by row shape on real Bolmo. Each cell is its own process, so a cell that runs out of memory fails loud and the next runs.

    python -m infra.aws_pg.jobs.bytegraft_rate --out /work/out
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

SHAPES = ((32, 256), (32, 1024), (16, 2048), (32, 2048), (8, 4096), (4, 8192), (2, 16384), (1, 24512))
CELLS = [(r, n, "bf16", 1) for r, n in SHAPES] + [(r, n, "f32", 1) for r, n in SHAPES]


def cell(rows: int, length: int, dtype: str, ckpt: int, out: pathlib.Path):
    import torch
    import torch.nn.functional as FN
    from infra.pg import bytegraft_fit as B
    from infra.pg import bytegraft_items as I
    from infra.pg import bytegraft_models as M
    from infra.pg import bytegraft_score as Z

    model = M.load("stage1_1b")
    tok = M.tokenizer_for("stage1_1b", model)
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    text = "\n".join(x["context"] + x["gold"] for x in I.load_smoke(12)) * 200
    ids = Z.prompt_ids(tok, text)
    assert len(ids) >= rows * length, len(ids)
    batch = {"rows": [ids[i * length:(i + 1) * length - 1] for i in range(rows)]}
    names = [n for n, _ in model.named_parameters() if n.startswith("model.layers.")]

    def loss(logits, x, mask):
        keep = x[:, 1:] != B.PAD_ID
        return FN.cross_entropy(logits[:, :-1][keep].float(), B.targets(x, mask, *torch.nonzero(keep).T))

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == "bf16")

    row = {"rows": rows, "length": length, "dtype": dtype, "ckpt": ckpt, "bytes": rows * length}
    with amp():
        grads = B.grad_pass(model, batch, loss, names)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3):
            B.grad_pass(model, batch, loss, names)
        torch.cuda.synchronize()
    assert len(grads) == len(names), (len(grads), len(names))
    row["tensors_with_grad"] = len(grads)
    row["train_s"] = (time.time() - t0) / 3
    row["train_bytes_s"] = rows * length / row["train_s"]
    row["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    model.eval()
    with torch.no_grad(), amp():
        B.forward(model, batch["rows"])
        t0 = time.time()
        for _ in range(3):
            B.forward(model, batch["rows"])
        torch.cuda.synchronize()
    row["forward_bytes_s"] = rows * length * 3 / (time.time() - t0)
    with (out / "cells.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def agree(out: pathlib.Path):
    """Same batch, same gradient? Plain F32 against each way of running it, by cosine over the whole body."""
    import torch
    import torch.nn.functional as FN
    from infra.pg import bytegraft_fit as B
    from infra.pg import bytegraft_items as I
    from infra.pg import bytegraft_models as M
    from infra.pg import bytegraft_score as Z

    model = M.load("stage1_1b")
    tok = M.tokenizer_for("stage1_1b", model)
    ids = Z.prompt_ids(tok, "\n".join(x["context"] + x["gold"] for x in I.load_smoke(12)) * 200)
    batch = {"rows": [ids[i * 256:(i + 1) * 256 - 1] for i in range(8)]}
    names = [n for n, _ in model.named_parameters() if n.startswith("model.layers.")]

    def loss(logits, x, mask):
        keep = x[:, 1:] != B.PAD_ID
        return FN.cross_entropy(logits[:, :-1][keep].float(), B.targets(x, mask, *torch.nonzero(keep).T))

    def read(dtype: str, ckpt: bool) -> torch.Tensor:
        model.gradient_checkpointing_disable()
        if ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == "bf16"):
            g = B.grad_pass(model, batch, loss, names)
        assert len(g) == len(names), (len(g), len(names))
        return torch.cat([g[n].flatten().float() for n in names])

    base, again = read("f32", False), read("f32", False)
    rows = {"f32_repeat": again, "f32_ckpt": read("f32", True), "bf16_plain": read("bf16", False), "bf16_ckpt": read("bf16", True)}
    report = {k: {"cosine": float(FN.cosine_similarity(base, v, dim=0)), "norm_ratio": float(v.norm() / base.norm())} for k, v in rows.items()}
    report["f32_norm"] = float(base.norm())
    (out / "agree.json").write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", default=None, help="rows,length,dtype,ckpt: one cell, in this process")
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cell == "agree":
        return agree(out)
    if a.cell:
        r, n, dtype, ckpt = a.cell.split(",")
        return cell(int(r), int(n), dtype, int(ckpt), out)
    subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_rate", "--out", a.out, "--cell", "agree"], check=True)
    failed = []
    for r, n, dtype, ckpt in CELLS:
        done = subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_rate", "--out", a.out, "--cell", f"{r},{n},{dtype},{ckpt}"])
        if done.returncode:
            failed.append([r, n, dtype, ckpt])
        (out / "metrics.json").write_text(json.dumps({"failed_cells": failed, "cells_done": len(CELLS)}, indent=1))


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
