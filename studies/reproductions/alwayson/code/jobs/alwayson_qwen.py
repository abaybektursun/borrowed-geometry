"""ALWAYSON job (studies/reproductions/alwayson/SPEC_qwen_alwayson.md §2-§5, §9): one load of Qwen3.5-0.8B, one forward over the windows with a hook on every
block's down_proj input, the sets computed from the banked ā and the weights.

    python -m studies.reproductions.alwayson.code.jobs.alwayson_qwen --items <s3 or local items.json> --corpus <s3 or local docs.jsonl.gz> \
        --edit <s3 or local edit_edit.npz> --out <dir> [--windows 2000 --length 512 --batch 16]

Stages, metrics.json rewritten after each:
  1. Known weights: sha256 of the bfloat16 bytes (row-major) of the stored base down_proj tensors of the loop blocks (read from the
     checkpoint's safetensors) against base_sha256 of the released edit manifest (in the items); the stored dtype and shape must equal the
     manifest's; failing input the blocks one below; identity the loaded parameter's hash against the checkpoint's. Written and NOT
     asserted here: a mismatch is reported and the measurement goes on; the job asserts it after the whole bank is written (so the job then
     exits non-zero with a complete bank, and the verdict reads the gate).
  2. Loop set: written, then asserted at once (§8: stop before the forward if L is wrong).
     Edit direction (§2 C_dir, weights only): the edit npz's sha256 must equal the items' (asserted); per loop block the edited tensor is
     rebuilt from the stored base tensor and the npz entries (alwayson.rebuild_edited), its bfloat16 hash compared with edited_sha256 (a
     reported check, not a stop), D = edited - base asserted zero outside the loop set's columns, u and sigma_1 / sigma_2 from the SVD of D
     on those columns, u . W_down[:, n] for every column; C_dir = the 64 largest |u . W_down[:, n]| per block.
  3. Windows (alwayson.windows), then the forward in three reads: windows [0, n_id), [n_id, n/2), [n/2, n). Half 1 = the first two reads,
     half 2 the third, the whole all three. The identity re-forward of [0, n_id) and its failing input (the hook on up_proj's output); the
     per-window means of the first ten windows (samples).
  4. Sets, C_norm, C_dir and C_rand counts, Spearman, the range gate, A1, A2, the version including position 0.
  5. abar.npz, samples/windows.jsonl, manifest.json, metrics.json with status done; then every gate asserts, and each failing input
     must have failed. Prints ALWAYSON_OK.

transformers: the job needs transformers.models.qwen3_5 (the AMI carries 5.9.0). The check reads the installed package's directory instead of
importing it: importlib.util.find_spec("transformers.models.qwen3_5") imports transformers itself, which would leave the old version in
sys.modules after the install. When absent, `pip install "transformers>=5.20,<6"` runs before transformers is imported; metrics.json records
the version and whether the install ran. Gated DeltaNet: transformers 5.20 has no config switch for it; its kernels resolve at import time
(flash-linear-attention / causal-conv1d when importable, else the torch reference path). The job sets USE_HUB_KERNELS=0 before the import and
passes use_kernels=False, so no Hub kernel is fetched, and records which path the installed packages give.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

from studies.reproductions.alwayson.code.pg import alwayson as A
from infra.pg import neurons_harvest as NH

N_SAMPLE_WINDOWS = 10
TOP_SAMPLE = 5
TOKENIZER_FILES = ("vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja")


def ensure_qwen3_5() -> bool:
    """True when transformers had to be installed (see the module docstring for why the check reads the directory)."""
    def present():
        importlib.invalidate_caches()
        spec = importlib.util.find_spec("transformers")
        assert spec is not None, "transformers is not installed"
        return (pathlib.Path(spec.submodule_search_locations[0]) / "models" / "qwen3_5").is_dir()
    assert "transformers" not in sys.modules, "transformers was imported before the qwen3_5 check"
    if present():
        return False
    subprocess.run([sys.executable, "-m", "pip", "install", "transformers>=5.20,<6"], check=True)
    assert present(), "transformers.models.qwen3_5 is still absent after the install"
    return True


def linear_attention_path() -> dict:
    fla, cc = importlib.util.find_spec("fla") is not None, importlib.util.find_spec("causal_conv1d") is not None
    return {"chunk_gated_delta_rule": "flash-linear-attention" if fla else "torch reference", "causal_conv1d": "causal-conv1d" if cc else "torch reference",
            "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS"), "use_kernels": False}


def file_hashes(model_dir) -> dict:
    d = pathlib.Path(model_dir)
    names = sorted(p.name for p in d.iterdir() if p.is_file() and (p.name.startswith("tokenizer") or p.name in TOKENIZER_FILES))
    return {"config.json": A.sha256_file(d / "config.json"), "tokenizer": {n: A.sha256_file(d / n) for n in names}}


def gate(value, ok: bool, failing: dict, identity: dict, **extra) -> dict:
    return {"value": value, "pass": bool(ok), "failing_input": failing, "identity": identity, **extra}


def run(model, tok, items: dict, items_path, docs, edit_path, model_dir, out, *, windows: int = 2000, length: int = 512, batch: int = 16,
        meta: dict | None = None, t_start: float | None = None) -> dict:
    import torch
    t_start = time.time() if t_start is None else t_start
    out = pathlib.Path(out)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    R, S, blocks = items["rules"], items["shape"], items["blocks"]
    W, H = S["width"], S["hidden"]
    loop = {b: items["loop_set"][str(b)] for b in blocks}
    sizes = {b: len(v) for b, v in loop.items()}
    per_block = set(items["counts"]["per_block"].values())
    assert len(per_block) == 1, per_block
    n_per = per_block.pop()
    layers = A.text_layers(model, S["n_blocks"], W)
    dev = next(model.parameters()).device
    m = {"spec": items["spec"], "status": "running", "started_utc": NH.utc(), "items_sha256": A.sha256_file(items_path), "rules": R,
         "args": {"windows": windows, "length": length, "batch": batch}, "blocks": blocks, "n_blocks": len(layers), "width": W,
         "dtype": str(next(model.parameters()).dtype), "device": str(dev), "model_class": type(model).__name__,
         "torch": torch.__version__, "timing_s": {}, "forwards": {"windows": 0, "calls": 0, "tokens": 0}, "gates": {}, **(meta or {})}
    write = lambda: NH.dump(out / "metrics.json", m)
    write()

    # 1. known weights ------------------------------------------------------------------------------------------------
    t0 = time.time()
    tmpl, man = items["name_template"], items["manifest"]["blocks"]
    names, fail_names = {b: tmpl.format(b) for b in blocks}, {b: tmpl.format(b - 1) for b in blocks}
    stored = A.stored_tensors(model_dir, list(names.values()) + list(fail_names.values()))
    ref = {str(b): man[str(b)]["base_sha256"] for b in blocks}
    hashes = {str(b): A.sha256_tensor(stored[names[b]]) for b in blocks}
    fail_hashes = {str(b): A.sha256_tensor(stored[fail_names[b]]) for b in blocks}
    kg, kf = A.known_gate(hashes, ref), A.known_gate(fail_hashes, ref)
    shapes = {str(b): list(stored[names[b]].shape) for b in blocks}
    shapes_ok = all(shapes[str(b)] == man[str(b)]["shape"] for b in blocks)
    dtypes = {str(b): str(stored[names[b]].dtype) for b in blocks}
    dtype_ok = all(dtypes[str(b)] == "torch." + man[str(b)]["dtype"] for b in blocks)
    loaded = {str(b): A.sha256_tensor(layers[b].mlp.down_proj.weight) for b in blocks}
    m["gates"]["known_weights"] = gate(
        {"hashes": hashes, "reference": ref, "per_block": kg["per_block"], "shapes": shapes, "shapes_ok": shapes_ok, "stored_dtype": dtypes,
         "dtype_ok": dtype_ok, "names": {str(b): names[b] for b in blocks}},
        kg["pass"] and shapes_ok and dtype_ok,
        {"what": "the stored tensors of the blocks one below", "names": {str(b): fail_names[b] for b in blocks}, "value": fail_hashes,
         "per_block": kf["per_block"], "failed": not kf["pass"]},
        {"what": "hash of the loaded parameter against the checkpoint's", "value": loaded, "pass": all(loaded[k] == hashes[k] for k in loaded)},
        convention="sha256 of the tensor's bytes in its stored dtype (bfloat16), row-major; base_sha256 of the released edit/manifest.json")
    m["timing_s"]["known_weights"] = round(time.time() - t0, 1)
    write()

    # 2. loop set (asserted before the forward) ---------------------------------------------------------------------------
    mb = {b: {"selected_neurons": man[str(b)]["selected_neurons"], "changed_values": man[str(b)]["changed_values"]} for b in blocks}
    lg = A.loop_gate(loop, mb, n_per, W, H)
    lf = A.loop_gate(A.shifted(loop, W), mb, n_per, W, H)
    li = A.loop_gate({b: list(v["selected_neurons"]) for b, v in mb.items()}, mb, n_per, W, H)
    m["gates"]["loop_set"] = gate(lg["per_block"], lg["pass"], {"what": "every index shifted by one (mod width)", "value": lf["per_block"], "failed": not lf["pass"]},
                                  {"what": "the manifest's selected_neurons as the loop set", "value": li["pass"]})
    write()
    assert lg["pass"], ("loop-set gate failed; stopping before the forward (§8)", lg)

    # 2b. the edit direction (C_dir, weights only) ------------------------------------------------------------------------------
    m["edit_npz_sha256"] = A.sha256_file(edit_path)
    assert m["edit_npz_sha256"] == items["sources"]["edit_npz"]["sha256"], ("the edit npz is not the one the items record", m["edit_npz_sha256"])
    z_edit = np.load(edit_path)
    edir, u_bank, proj, svals = {}, [], {}, []
    for b in blocks:
        e = man[str(b)]
        idx, val = z_edit[e["npz_key"] + "_idx"], z_edit[e["npz_key"] + "_val"]
        edited = A.rebuild_edited(stored[names[b]], idx, val)
        d = A.edit_direction(stored[names[b]], edited, loop[b])
        sha = A.sha256_tensor(edited)
        edir[str(b)] = {"npz_key": e["npz_key"], "n_entries": int(idx.size), "edited_sha256": sha, "edited_sha256_reference": e["edited_sha256"],
                        "edited_sha256_ok": sha == e["edited_sha256"], "nonzero_columns": d["nonzero_columns"], "rank1_ratio": d["rank1_ratio"],
                        "singular_values_top5": d["singular_values"][:5].tolist()}
        u_bank.append(d["u"])
        svals.append(d["singular_values"])
        proj[b] = d["proj"]
    cdir = A.c_dir(proj, sizes)
    m["edit_direction"] = {"per_block": edir, "edited_sha256_ok": all(v["edited_sha256_ok"] for v in edir.values()),
                           "rule": "D = rebuilt edited - base (fp32) on the loop set's columns; u its top left singular vector; rank1_ratio sigma_1 / sigma_2; "
                                   "edited_sha256_ok is a reported check, not a stop"}
    write()

    # 3. windows and the forward -------------------------------------------------------------------------------------------
    t0 = time.time()
    win = A.windows(docs, tok, windows, length, R["window_seed"])
    m["windows"] = {k: win[k] for k in ("sha256", "n_docs", "n_eligible", "n_tokens_corpus", "n", "length", "seed", "rule")}
    m["corpus_sha256"] = A.sha256_file(docs)
    m["timing_s"]["windows"] = round(time.time() - t0, 1)
    write()
    toks, n_id, half = win["tokens"], R["identity_windows"], windows // 2
    assert windows % 2 == 0 and 0 < n_id < half and N_SAMPLE_WINDOWS <= windows, (windows, n_id)

    def bg(x, site="down_proj_input"):
        r = A.background_means(model, x, batch, site)
        f = m["forwards"]
        f["windows"], f["calls"], f["tokens"] = f["windows"] + len(x), f["calls"] + -(-len(x) // batch), f["tokens"] + x.size
        return r

    t0 = time.time()
    p_id = bg(toks[:n_id])
    m["hooked"] = p_id["hooked"]
    write()
    p_rest = bg(toks[n_id:half])
    write()
    p_h2 = bg(toks[half:])
    m["timing_s"]["forward_main"] = round(time.time() - t0, 1)
    m["tokens_per_second_main"] = windows * length / (time.time() - t0)
    write()
    h1, h2, whole = A.means(p_id, p_rest), A.means(p_h2), A.means(p_id, p_rest, p_h2)
    assert whole["count"] == windows * (length - 1) and whole["n_windows"] == windows, whole["count"]
    first = A.means(p_id)["abar"]
    t0 = time.time()
    second = A.means(bg(toks[:n_id]))["abar"]
    upproj = A.means(bg(toks[:n_id], "up_proj_output"))["abar"]
    ig, igf = A.identity_gate(first, second, R["identity_tol"]), A.identity_gate(first, upproj, R["identity_tol"])
    m["gates"]["identity"] = gate(ig["max_abs_diff"], ig["pass"],
                                  {"what": "the re-forward with the hook on up_proj's output", "value": igf["max_abs_diff"], "failed": not igf["pass"]},
                                  {"value": None, "reason": "the gate is itself the identity pair of the forward"},
                                  tol=R["identity_tol"], max_abs_abar=ig["max_abs_abar"], n_windows=n_id, rule="max |ā(read 1) - ā(read 2)| over every block and neuron")
    per_window = [A.means(bg(toks[i:i + 1]))["abar"] for i in range(N_SAMPLE_WINDOWS)]
    m["timing_s"]["forward_identity_and_samples"] = round(time.time() - t0, 1)
    write()

    # 4. sets, controls, Spearman, range ------------------------------------------------------------------------------------
    t0 = time.time()
    abar, mabs = whole["abar"], whole["mabs"]
    assert np.isfinite(abar).all() and np.isfinite(mabs).all(), "ā or m is not finite"
    st = A.sets(abar, R["frac"])
    assert (st["k1"], st["k2"]) == (R["k1"], R["k2"]), (st["k1"], st["k2"], R)
    st1, st2 = A.sets(h1["abar"], R["frac"]), A.sets(h2["abar"], R["frac"])
    sg = A.split_gate(st1["T1"], st2["T1"], R["jaccard_min"], blocks)
    sgf = A.split_gate(st1["T1"], A.permuted_within_block(st2["T1"], W, R["split_permutation_seed"]), R["jaccard_min"], blocks)
    sgi = A.split_gate(st1["T1"], st1["T1"], R["jaccard_min"], blocks)
    m["gates"]["split_half"] = gate(sg["jaccard"], sg["pass"],
                                    {"what": "half 2's T1 with neuron indices permuted within block", "value": sgf["jaccard"], "min": sgf["min"], "failed": not sgf["pass"]},
                                    {"what": "half 1's T1 against itself", "value": sgi["min"]}, min=sg["min"], blocks=blocks, min_all_blocks=sg["min_all_blocks"],
                                    threshold=R["jaccard_min"], halves=[[0, half], [half, windows]],
                                    rule="Jaccard of the halves' T1 in every block (reported); the gate reads the minimum over the loop blocks")
    rg = A.range_gate(st, blocks, R["range_ratio"])
    m["gates"]["range"] = gate(rg["cut_over_median"], rg["pass"], {"what": "none: a reported gate", "value": None, "failed": None},
                               {"value": None, "reason": "reported gate; it decides whether H_size is read"}, cut=rg["cut"],
                               median_abs_abar=rg["median_abs_abar"], threshold=R["range_ratio"], counted=False)
    cl = A.count_in(loop, st)
    cn = A.colnorms(model)
    cnorm = A.c_norm(cn, sizes)
    st_p0 = A.sets(whole["abar_with_pos0"], R["frac"])
    m["results"] = {
        "A1": cl["T1"], "A2": cl["T2"], "loop": cl,
        "A2_room": A.a2_room(st, sizes, R["a_line"]),
        "C_norm": {"set": {str(b): v for b, v in cnorm.items()}, **A.count_in(cnorm, st)},
        "C_dir": {"set": {str(b): v for b, v in cdir.items()}, **A.count_in(cdir, st)},
        "C_rand": A.c_rand_counts(st, sizes, R["n_rand"], at_least=cl["T1"]),
        "ranks": A.member_ranks(abar, mabs, loop),
        "T1": {str(b): st["T1"][b].tolist() for b in blocks}, "cut1": st["cut1"].tolist(), "cut2": st["cut2"],
        "median_abs_abar": st["median"].tolist(), "T2_per_block": st["T2_per_block"].tolist(),
        "T2_share_last6": float(st["T2_per_block"][-6:].sum() / st["k2"]),
        "including_pos0": {"A1": A.count_in(loop, st_p0)["T1"], "A2": A.count_in(loop, st_p0)["T2"], "T2_per_block": st_p0["T2_per_block"].tolist()},
        "spearman": A.spearman_blocks(abar, cn, R["n_boot"], R["boot_seed"]),
    }
    m["timing_s"]["sets"] = round(time.time() - t0, 1)
    write()

    # 5. bank ---------------------------------------------------------------------------------------------------------------
    np.savez_compressed(out / "abar.npz", abar=abar, mabs=mabs, abar_half1=h1["abar"], abar_half2=h2["abar"], mabs_half1=h1["mabs"],
                        mabs_half2=h2["mabs"], abar_with_pos0=whole["abar_with_pos0"], abar_id_first=first, abar_id_second=second,
                        abar_id_upproj=upproj, colnorm=cn, u=np.stack(u_bank), u_proj=np.stack([proj[b] for b in blocks]),
                        edit_singular_values=np.stack(svals), tokens_sha256=np.array(win["sha256"]), doc_ids=np.array(win["doc_ids"]))
    dec = NH.decoder(tok)
    with open(out / "samples" / "windows.jsonl", "w") as f:
        f.write(json.dumps({"hooked": m["hooked"], "rule": f"per window: the {TOP_SAMPLE} neurons of each loop block with the largest |ā| over the corpus "
                            "(their corpus ā and m, and their mean a over this window's positions 1..), and the window's own top 5 by |mean a|",
                            "top_abar": {str(b): [{"neuron": int(k), "abar": float(abar[b, k]), "mabs": float(mabs[b, k])}
                                                  for k in A.top_idx(np.abs(abar[b]).astype(np.float64), TOP_SAMPLE)] for b in blocks}}) + "\n")
        for i in range(N_SAMPLE_WINDOWS):
            rec = {"window": i, "doc_id": win["doc_ids"][i], "text": dec(toks[i]), "blocks": {}}
            for b in blocks:
                top = A.top_idx(np.abs(abar[b]).astype(np.float64), TOP_SAMPLE)
                own = A.top_idx(np.abs(per_window[i][b]).astype(np.float64), TOP_SAMPLE)
                rec["blocks"][str(b)] = {"corpus_top": [{"neuron": int(k), "abar": float(abar[b, k]), "window_mean": float(per_window[i][b, k])} for k in top],
                                         "window_top": [{"neuron": int(k), "window_mean": float(per_window[i][b, k]), "abar": float(abar[b, k]),
                                                         "in_loop_set": int(k) in set(loop[b])} for k in own]}
            f.write(json.dumps(rec) + "\n")
    NH.dump(out / "manifest.json", {"items": {"path": str(items_path), "sha256": m["items_sha256"]}, "corpus": {"path": str(docs), "sha256": m["corpus_sha256"]},
                                    "edit_npz": {"path": str(edit_path), "sha256": m["edit_npz_sha256"]},
                                    "model_dir": str(model_dir), "files": file_hashes(model_dir), "windows": {"doc_ids": win["doc_ids"], "tokens_sha256": win["sha256"]},
                                    **{k: m[k] for k in ("model", "transformers", "transformers_install_ran", "torch") if k in m}})
    if dev.type == "cuda":
        m["memory_max_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
    m["timing_s"]["wall_total"] = round(time.time() - t_start, 1)
    m["status"] = "done"
    m["finished_utc"] = NH.utc()
    write()

    counted = ("known_weights", "loop_set", "split_half", "identity")
    failed = [g for g in counted if not m["gates"][g]["pass"]]
    broken = [g for g in counted if not m["gates"][g]["failing_input"]["failed"]]
    assert m["gates"]["known_weights"]["identity"]["pass"], "the loaded down_proj weights are not the checkpoint's"
    assert not broken, f"failing inputs that did not fail: {broken}"
    assert not failed, f"gates failed: {failed} (the bank is complete; the verdict reads them)"
    return m


def load(local: str, shape: dict):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
    cfg = AutoConfig.from_pretrained(local)
    tc = cfg.text_config
    got = {"model_type": cfg.model_type, "n_blocks": tc.num_hidden_layers, "hidden": tc.hidden_size, "width": tc.intermediate_size}
    assert got == {"model_type": "qwen3_5", **shape}, f"config {got}, expected {shape}"
    model = AutoModelForImageTextToText.from_pretrained(local, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa",
                                                        use_kernels=False).eval()
    model.requires_grad_(False)
    assert type(model).__name__ == "Qwen3_5ForConditionalGeneration", type(model).__name__
    return model, AutoTokenizer.from_pretrained(local), {"layer_types": list(tc.layer_types), "hidden_act": tc.hidden_act}


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--edit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=2000)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    return ap


def main():
    t_start = time.time()
    a = parser().parse_args()
    from infra.aws_pg.jobs.neurons_harvest import download, fetch
    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()
    os.environ["USE_HUB_KERNELS"] = "0"
    installed = ensure_qwen3_5()
    import torch
    import transformers
    import transformers.models.qwen3_5  # noqa: F401  (asserts the module exists)
    assert torch.cuda.is_available(), "no CUDA on this instance"
    items_path = fetch(a.items, "alwayson/items.json")
    items = json.loads(pathlib.Path(items_path).read_text())
    docs = fetch(a.corpus, "alwayson/docs.jsonl.gz")
    edit_path = fetch(a.edit, "alwayson/edit_edit.npz")
    local, sha, rec = download(items["model"]["repo"], items["model"]["revision"])
    assert sha == items["model"]["revision"], (sha, items["model"]["revision"])
    t0 = time.time()
    model, tok, info = load(local, items["shape"])
    meta = {"transformers": transformers.__version__, "transformers_install_ran": installed, "linear_attention": linear_attention_path(),
            "model": {**items["model"], "snapshot_sha": sha, **info}, "download": rec, "load_s": round(time.time() - t0, 1),
            "device_name": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "pg_git_sha": os.environ.get("PG_GIT_SHA"),
            "gpu_memory_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9}
    m = run(model, tok, items, items_path, docs, edit_path, local, a.out, windows=a.windows, length=a.length, batch=a.batch, meta=meta, t_start=t_start)
    print("ALWAYSON_OK", json.dumps({"A1": m["results"]["A1"], "A2": m["results"]["A2"], "C_dir_T1": m["results"]["C_dir"]["T1"], "wall_s": m["timing_s"]["wall_total"]}), flush=True)


if __name__ == "__main__":
    main()
