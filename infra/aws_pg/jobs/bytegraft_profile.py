"""Where does the time go? One forward, decode and fit profile on real Bolmo, so budgets rest on a measured cause.

    python -m infra.aws_pg.jobs.bytegraft_profile --out /work/out
"""
from __future__ import annotations

import argparse
import cProfile
import json
import pathlib
import pstats
import time


def top(pr, n=28) -> list:
    st = pstats.Stats(pr)
    st.sort_stats("tottime")
    rows = sorted(st.stats.items(), key=lambda kv: -kv[1][2])[:n]
    return [{"fn": f"{k[0].split('/')[-1]}:{k[1]}:{k[2]}", "calls": v[1], "tottime": round(v[2], 3), "cumtime": round(v[3], 3)} for k, v in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from infra.pg import bytegraft_items as I
    from infra.pg import bytegraft_models as M
    from infra.pg import bytegraft_score as Z

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = {}
    model = M.load("final_1b")
    tok = M.tokenizer_for("final_1b", model)
    items = I.load_smoke(12)[:60]
    ids = [torch.tensor([Z.prompt_ids(tok, x["context"])]).cuda() for x in items]
    n_bytes = sum(int(x.shape[1]) for x in ids)

    def save():
        (out / "metrics.json").write_text(json.dumps(m, indent=1))

    with torch.no_grad():
        model(ids[0])
        pr = cProfile.Profile()
        t0 = time.time(); pr.enable()
        for x in ids:
            model(x)
        pr.disable(); dt = time.time() - t0
        m["forward"] = {"bytes": n_bytes, "seconds": dt, "bytes_s": n_bytes / dt, "top": top(pr)}
        save()

        t0 = time.time()
        exp = [model.model.expand_byte_ids(x) if hasattr(model.model, "expand_byte_ids") else None for x in ids]
        m["expand_direct_s"] = time.time() - t0
        save()

        pr = cProfile.Profile()
        t0 = time.time(); pr.enable()
        rows = [Z.decode(model, tok, x) for x in items[:24]]
        pr.disable(); dt = time.time() - t0
        n_gen = sum(len(r["generated"]) for r in rows)
        m["decode"] = {"items": 24, "generated": n_gen, "seconds": dt, "bytes_s": n_gen / dt, "top": top(pr)}
        save()

        for b in (1, 4, 16, 64):
            long_ids = torch.cat([ids[0]] * 8, dim=1)
            batch = long_ids.repeat(b, 1)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(3):
                model(batch)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 3
            m[f"forward_batch_{b}"] = {"bytes": int(batch.numel()), "seconds": dt, "bytes_s": batch.numel() / dt}
            save()
    # Long rows, as Stage 2 trained: forward and one masked-free train step, F32 and BF16 autocast.
    text = "\n".join(x["context"] + x["gold"] for x in items) * 12
    row = torch.tensor([Z.prompt_ids(tok, text)[:24576]]).cuda()
    m["row_len"] = int(row.shape[1])
    save()
    for b in (1, 4, 8, 16):
        batch = row.repeat(b, 1)
        with torch.no_grad():
            model(batch)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(2):
                model(batch)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 2
        m[f"long_forward_{b}"] = {"bytes": int(batch.numel()), "seconds": dt, "bytes_s": batch.numel() / dt}
        save()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters()], lr=1e-6)
    for dtype in (torch.float32, torch.bfloat16):
        for b in (4, 8, 16):
            batch = row.repeat(b, 1)[:, :24512]    # a multiple of 64
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for i in range(3):
                t0 = time.time()
                with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
                    logits = model(batch).logits
                    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
                loss.backward()
                opt.step(); opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                ts.append(time.time() - t0)
            dt = min(ts[1:])
            m[f"long_train_{dtype}_{b}"] = {"bytes": int(batch.numel()), "seconds": dt, "bytes_s": batch.numel() / dt,
                                            "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
            save()
    print("BYTEGRAFT_PROFILE_OK", flush=True)


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
