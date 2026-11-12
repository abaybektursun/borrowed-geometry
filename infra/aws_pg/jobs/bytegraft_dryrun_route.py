"""BYTEGRAFT `route_1` dry run (`bytegraft_route.py`), runnable alone: the route hook's identity pair and positive control on the join dry
run's fakes and the three registered failing inputs (rotary left out, key rows shifted by one, the two models' values swapped); every
sentence branch, with interval ends compared after rounding to 9 decimals; the job end to end. No weights, no GPU, no network.
    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_route [--out <dir>]
Prints BYTEGRAFT_DRYRUN_ROUTE_OK.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import subprocess
import sys
import time

from infra.aws_pg.jobs import bytegraft_dryfolder as DRY
from infra.aws_pg.jobs import bytegraft_dryrun_join as D
from infra.aws_pg.jobs import bytegraft_dryrun_select as SD
from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.aws_pg.jobs import bytegraft_route as R
from infra.aws_pg.jobs import bytegraft_select as SEL
from infra.aws_pg.jobs.bytegraft_dryrun_core import COUNT, check
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_score as Z

REPO = pathlib.Path(__file__).resolve().parents[3]


def fixture(tmp: pathlib.Path) -> dict:
    """The select dry run's files (test and fresh items, join_3's main-alone rows, join_4's deciding rows, pair_1's rows), with join_3's
    other-item pairs drawn by its rule inside the test items."""
    fx = SD.files(tmp)
    pub = {x["id"]: x for x in I.load_set(fx["root"] / "published.jsonl")}
    others = BJ.pick_others(fx["test"], {}, pub, Z.YES_NO)
    (fx["root"] / "j3_metrics.json").write_text(json.dumps({"steps": {"items": {"ids": [x["id"] for x in fx["test"]], "others": others}}}))
    return fx


def test_hook(tmp: pathlib.Path) -> None:
    lib = D.boot(tmp, "diff_core", D.dev_items())
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = R.RouteJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, o.tok, D.order())
    x = BJ.strictify(SD.edit_items("published", SD.TEST)[0], Z)
    ids = [J.otok.bos_token_id] + J.otok.encode(x["context"], add_special_tokens=False)
    st = {k: J.start(k, x, False) for k in ("F", "S")}
    J.templates, J.diff_item = {x["id"]: BJ.template_bytes(x)}, x["id"]
    read = {}
    for cell, defect in (("rnone", None), ("rjoin", None), ("rnone", "no_rotary"), ("rnone", "shift_keys"), ("rnone", "swap_values"), ("w_only", None), ("v_only", None)):
        J.defect = defect
        J.host(ids, st, cell, contextlib.nullcontext(), None, len(ids))
        read[(cell, defect)] = dict(J.last_record)
    J.defect = None
    g = {k: (v["gap_main"], v["gap_f"]) for k, v in read.items() if k[1] is None}
    check("route hook on the fakes: in every cell's forward, main's weights and values give main's own o_proj output and F's weights and "
          "values give F's own o_proj input within head_pattern's tolerance at the deciding rows; F's moved weights sum to 1",
          bool(read[("rnone", None)]["rows"]) and all(a <= R.TOL and b <= R.TOL for a, b in g.values()) and R.sums_to_one(read[("w_only", None)]["sum_dev"]), g)
    # The fakes' donor and host share their value projections and their heads have dimension 2, so the failing inputs barely move them;
    # they are registered on a random attention layer of the real structure against an independent reference computation.
    import torch
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self, seed):
            super().__init__()
            torch.manual_seed(seed)
            self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(16, 16, bias=False) for _ in range(4))
            self.q_norm, self.k_norm, self.head_dim = nn.RMSNorm(16), nn.RMSNorm(16), 4
    a1, a2 = Tiny(1), Tiny(2)
    gen = torch.Generator().manual_seed(3)
    h, ang = torch.randn(7, 16, generator=gen), torch.randn(7, 4, generator=gen) * 2
    pe = (torch.cos(ang), torch.sin(ang))

    def reference(a, row):
        with torch.no_grad():
            q, k, v = (t.view(7, 4, 4).transpose(0, 1) for t in (a.q_norm(a.q_proj(h)), a.k_norm(a.k_proj(h)), a.v_proj(h)))
            rot = lambda t: torch.cat((-t[..., 2:], t[..., :2]), -1)      # noqa: E731
            q, k = q * pe[0] + rot(q) * pe[1], k * pe[0] + rot(k) * pe[1]
            sc = (q @ k.transpose(1, 2)) / 2.0
            sc = sc.masked_fill(~torch.ones(7, 7, dtype=torch.bool).tril(), float("-inf")).softmax(-1)
            return (sc @ v)[:, row]

    def route(defect, row, swap=False):
        with torch.no_grad():
            q, k, v = R.qkv(a1, h, pe, 4, defect)
            vals = R.qkv(a2, h, pe, 4)[2] if swap else v
            return torch.einsum("hk,hkd->hd", R.weights(q, k, row, 4), vals[:, :row + 1])
    ref = reference(a1, 6)
    gap = lambda z: float((z - ref).abs().max()) / float(ref.abs().max())      # noqa: E731
    gaps = {"none": gap(route(None, 6)), "no_rotary": gap(route("no_rotary", 6)), "shift_keys": gap(route("shift_keys", 6)), "swap_values": gap(route(None, 6, True))}
    check("route arithmetic on a random attention layer of the real structure: the route path equals an independent reference computation "
          "within the tolerance; each registered failing input (rotary left out, key rows shifted by one, another model's values in the "
          "identity pair) misses it by more than the tolerance", gaps["none"] <= R.TOL and all(gaps[k] > R.TOL for k in ("no_rotary", "shift_keys", "swap_values")), gaps)


def test_cells() -> None:
    """cell_row on a random pair of attention layers of the real structure (main and F) with a row map that is not one to one, against a
    reference written from the definition; its registered failing inputs."""
    import torch
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self, seed):
            super().__init__()
            torch.manual_seed(seed)
            self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(16, 16, bias=False) for _ in range(4))
            self.q_norm, self.k_norm, self.head_dim = nn.RMSNorm(16), nn.RMSNorm(16), 4
    main_, fm = Tiny(1), Tiny(2)
    gen = torch.Generator().manual_seed(5)
    hm, hf = torch.randn(5, 16, generator=gen), torch.randn(5, 16, generator=gen)
    pm, pf = [(torch.cos(a), torch.sin(a)) for a in (torch.randn(5, 4, generator=gen) * 2, torch.randn(5, 4, generator=gen) * 2)]
    hsp = [(0, 0), (0, 2), (2, 3), (3, 5), (5, 8)]     # main rows 1 and 2 lie inside F row 1; main row 3 spans F rows 2 and 3
    fsp = [(0, 0), (0, 3), (3, 4), (4, 5), (5, 8)]
    f2h_def, h2f_def = [0, 2, 3, 3, 4], [0, 1, 1, 3, 4]  # by the last-byte rule, written out by hand
    with torch.no_grad():
        def ref_parts(a, h, pe):
            q, k, v = (t.view(5, 4, 4).transpose(0, 1) for t in (a.q_norm(a.q_proj(h)), a.k_norm(a.k_proj(h)), a.v_proj(h)))
            rot = lambda t: torch.cat((-t[..., 2:], t[..., :2]), -1)      # noqa: E731
            q, k = q * pe[0] + rot(q) * pe[1], k * pe[0] + rot(k) * pe[1]
            sc = ((q @ k.transpose(1, 2)) / 2.0).masked_fill(~torch.ones(5, 5, dtype=torch.bool).tril(), float("-inf")).softmax(-1)
            return sc, v
        sm, vm_ = ref_parts(main_, hm, pm)
        sf, vf_ = ref_parts(fm, hf, pf)
        q, qF = 4, 4
        Ah = torch.zeros(4, 5)
        for j in range(5):
            Ah[:, f2h_def[j]] += sf[:, qF, j]
        want_w = torch.einsum("hk,hkd->hd", Ah, vm_).reshape(-1) @ main_.o_proj.weight.T
        want_v = torch.einsum("hk,hkd->hd", sm[:, q], vf_[:, h2f_def]).reshape(-1) @ fm.o_proj.weight.T
        m = R.qkv(main_, hm, pm, 4) + (main_.o_proj.weight,)
        f = R.qkv(fm, hf, pf, 4) + (fm.o_proj.weight,)
        f2h, _ = R.key_map(fsp, hsp, 5)
        h2f, _ = R.key_map(hsp, fsp, 5)
        rel = lambda a, b: float((a - b).abs().max()) / float(b.abs().max())      # noqa: E731
        got_w, got_v = R.cell_row("w_only", q, qF, m, f, f2h, h2f, 4)[0], R.cell_row("v_only", q, qF, m, f, f2h, h2f, 4)[0]
        bad = {"wrong o_proj": rel(R.cell_row("w_only", q, qF, m[:3] + (f[3],), f, f2h, h2f, 4)[0], want_w),
               "wrong value source": rel(R.cell_row("w_only", q, qF, m[:2] + (f[2], m[3]), f, f2h, h2f, 4)[0], want_w),
               "row map off by one": rel(R.cell_row("w_only", q, qF, m, f, [min(r + 1, 4) for r in f2h], h2f, 4)[0], want_w),
               "v_only, map off by one": rel(R.cell_row("v_only", q, qF, m, f, f2h, [min(r + 1, 4) for r in h2f], 4)[0], want_v)}
        dropped = R.cell_row("w_only", q, qF, m, f, [0, None, 3, 3, 4], h2f, 4)[3]
    check("route cells against the definition: with a row map that is not one to one, w_only (F's softmax moved onto main's rows by the "
          "last-byte rule, over main's values, main's o_proj) and v_only (main's softmax over F's value at the holding row, F's o_proj) equal "
          "the reference within the tolerance; key_map gives the hand-written maps; each registered failing input (the wrong o_proj, the wrong "
          "value source, the map off by one) misses it; a map that drops a row fails known answer 3's rule",
          f2h == f2h_def and h2f == h2f_def and rel(got_w, want_w) <= R.TOL and rel(got_v, want_v) <= R.TOL and all(v > R.TOL for v in bad.values())
          and not R.sums_to_one(dropped), (rel(got_w, want_w), rel(got_v, want_v), bad, dropped))


def test_sentences() -> None:
    v = lambda lo, hi: {"mean": (lo + hi) / 2, "lo": lo, "hi": hi}      # noqa: E731
    up, zero_, tiny = v(0.05, 0.2), v(-0.05, 0.05), v(1.7e-18, 0.1)
    w = (R.R_REACH, R.R_NOTHING, R.R_PART)
    check("route sentences: reaches when join − cell holds 0 on both item sets (an end of 1.7e-18 reads as 0 after rounding to 9 "
          "decimals), nothing when cell − none holds 0 on both, part when both are above 0 on both, else mixed; select_3's raw sentence "
          "with ends 1.7e-18 and 0.0 now reads matching",
          R.route_word(up, up, zero_, tiny, w) == R.R_REACH and R.route_word(zero_, zero_, up, up, w) == R.R_NOTHING
          and R.route_word(up, up, up, up, w) == R.R_PART and R.route_word(up, zero_, up, up, w) == SEL.MIXED
          and R.holds0(tiny) and SEL.ends(tiny) == (0.0, 0.1) and SEL.raw_word(tiny, v(0.0, 0.1)) == SEL.RAW_MATCH)


def test_job(tmp: pathlib.Path) -> None:
    fx = fixture(tmp / "job")
    root, out = fx["root"], tmp / "job" / "route" / "out"
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_route", "--core", "infra.aws_pg.jobs.bytegraft_dryrun_join:diff_core", "--out", str(out),
           "--work", str(out.parent / "work"), "--published", str(root / "published.jsonl"), "--items-from", str(root / "j3.jsonl"),
           "--ids-from", str(root / "j3_metrics.json"), "--per-task", "2", "--join4-from", str(root / "j4.jsonl"),
           "--fresh-from", str(root / "pair1_metrics.json"), "--pair1-decodes", str(root / "pair1.jsonl")]
    res = subprocess.run(cmd, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True)
    m = json.loads((out / "metrics.json").read_text())
    st = m["steps"]
    rows = [json.loads(z) for z in (out / "decodes.jsonl").read_text().splitlines()] if (out / "decodes.jsonl").exists() else []
    import collections
    got = collections.Counter((z["set"], z["condition"]) for z in rows)
    r = st.get("results", {}).get("route", {}).get("all", {}).get("strict", {})
    want = {**{("test", c): len(fx["test"]) for c in ("w_only", "v_only", "w_other")}, **{("fresh", c): len(fx["fresh"]) for c in ("w_only", "v_only", "w_other", "join")}}
    check("route job: exits 0 with its marker; known answers 1 to 4 true (the identity pair and the positive control reproduce the stored "
          "texts within tolerance at every step, weights sum to 1, every other item is another item of the task); both sentences in their "
          "words, again on the items with no unmatched row; rows for the three new cells on both item sets and the join on the fresh items",
          res.returncode == 0 and "BYTEGRAFT_ROUTE_OK" in res.stdout and all(st["summary"]["gates"].values()) and len(st["summary"]["gates"]) == 7
          and "control_matched_on" in st["results"] and "unmatched_deciding_steps" in st["results"] and "moved_by_rule" in st["results"]
          and "moved by the last-byte rule" in res.stdout
          and r.get("re_routing", "").split(",")[0] in (R.R_REACH, R.R_NOTHING, R.R_PART, SEL.MIXED) and r.get("values") in (R.V_REACH, R.V_NOTHING, R.V_PART, SEL.MIXED)
          and "no_unmatched_row" in st["results"]["route"] and dict(got) == want, (dict(got), res.stderr[-3000:]))


def test_registered(tmp: pathlib.Path) -> None:
    """Each of route_1's gates on its registered failing input: an altered stored main-alone row stops at 1, an altered stored deciding
    row at 2, an item paired with itself at 4 (the job, end to end); an unnormalized weight row fails known answer 3's rule."""
    import torch
    fx = fixture(tmp / "reg")
    root = fx["root"]
    base = {"published": root / "published.jsonl", "items-from": root / "j3.jsonl", "ids-from": root / "j3_metrics.json", "join4-from": root / "j4.jsonl"}

    def run(name, **over):
        out = tmp / "reg" / name / "out"
        paths = {**base, **over}
        cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_route", "--core", "infra.aws_pg.jobs.bytegraft_dryrun_join:diff_core", "--out", str(out),
               "--work", str(out.parent / "work"), "--per-task", "2", "--fresh-from", str(root / "pair1_metrics.json"), "--pair1-decodes", str(root / "pair1.jsonl")]
        cmd += [x for k, v in paths.items() for x in (f"--{k}", str(v))]
        res = subprocess.run(cmd, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True)
        return res.returncode, json.loads((out / "metrics.json").read_text())["status"]

    def altered(src, name, cond):
        rows = [json.loads(z) for z in src.read_text().splitlines()]
        k = next(i for i, r in enumerate(rows) if r["condition"] == cond)
        rows[k]["generated"] = rows[k]["generated"][:-1] + ("x" if rows[k]["generated"][-1:] != "x" else "y")
        dst = root / name
        dst.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return dst
    m = json.loads((root / "j3_metrics.json").read_text())
    first = m["steps"]["items"]["ids"][0]
    m["steps"]["items"]["others"][first] = {"id": first, "gold": "QQ", "from": "sample"}
    (root / "j3_metrics_self.json").write_text(json.dumps(m))
    got = {"1": run("ka1", **{"items-from": altered(root / "j3.jsonl", "j3_bad.jsonl", "O")}),
           "2": run("ka2", **{"join4-from": altered(root / "j4.jsonl", "j4_bad.jsonl", "deciding")}),
           "4": run("ka4", **{"ids-from": root / "j3_metrics_self.json"})}
    check("route registered inputs: an altered stored main-alone row stops the job at known answer 1, an altered stored deciding row at 2, an "
          "item paired with itself at 4 (3's input, a map that drops a row, is in test_cells)",
          got == {"1": (1, "stopped: known answer 1"), "2": (1, "stopped: known answer 2"), "4": (1, "stopped: known answer 4")}, got)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    a = ap.parse_args()
    tmp = DRY.start("bytegraft_dryrun_route", a.out)
    t0 = time.time()
    test_hook(tmp)
    test_cells()
    test_sentences()
    test_job(tmp)
    test_registered(tmp)
    print(f"checks: {COUNT['checks']}; {round(time.time() - t0, 1)} s")
    DRY.done(tmp)
    print("BYTEGRAFT_DRYRUN_ROUTE_OK")


if __name__ == "__main__":
    main()
