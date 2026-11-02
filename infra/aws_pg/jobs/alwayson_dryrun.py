"""Weight-free dry run of ALWAYSON (studies/alwayson/SPEC_qwen_alwayson.md §9 item 2). Nothing is downloaded or installed; CPU only.

    python -m infra.aws_pg.jobs.alwayson_dryrun --out <dir>

1. alwayson.selfcheck() on random tensors; alwayson_qwen.ensure_qwen3_5() in a fresh interpreter finds the local qwen3_5 module without
   importing transformers and installs nothing.
2. A tiny random Qwen3_5ForCausalLM (Qwen3_5TextConfig: 4 blocks, layer_types linear/full/linear/full, hidden 64, FFN 96, vocab 384) in bf16
   with a planted answer: the embedding's coordinate 0 is 1.0 for every token, so after each norm that coordinate is large and positive; in
   every block 10 neurons get gate and up rows alpha_j e_0 (alpha_j = 0.2 + 0.02 j), so their a = silu(alpha_j x_0) alpha_j x_0 is large and
   positive at every position, and their down_proj columns are zeroed (the stream keeps coordinate 0; C_norm cannot pick them). Known
   answers: T1 of every block is its planted ten; T2 lies inside the planted 40; the range gate passes; C_norm in T1 is 0. Saved with
   save_pretrained beside the tiny tokenizer (neuron_off_dryrun.tiny_tokenizer, no BOS), so the job reads the stored tensors from disk.
3. A fake corpus in the W1 line format ({"i", "shard", "band", "text"}): 60 documents decoded from 700 random token ids and 6 from 200
   (the window rule must drop those six).
4. A fake frozen manifest for blocks 1 and 3: 8 selected neurons per block (planted j = 5..9, two unplanted with index <= 10, one unplanted
   above), sha256 by the "stored" convention, changed_values 8 x 64. Items by build_items.build with the rules scaled to the tiny width
   (frac 0.1: k1 10, k2 38; A line 4 of 16; no-room stamp below 8; B1 margin 2; identity on the first 8 of 40 windows).
5. alwayson_qwen.run on CPU, then the known answers: A1 = A2 = 10, T1 = planted, T2 inside the planted set, C_norm in T1 = 0, every counted gate
   passing with its failing input failing, the identity difference exactly 0, 66 documents read and 60 eligible, 66 windows forwarded.
6. verdict_alwayson.py: exit 4 on the bank without abar.npz (nothing written), exit 0 on the bank (A1 not refuted, B1 refuted), exit 1 under each
   of loop_shifted, split_permuted, hook_up_proj and known_shifted, each naming its gate.
Prints ALWAYSON_DRYRUN_OK only when all hold.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import torch

from infra.aws_pg.jobs import alwayson_qwen as JOB
from infra.aws_pg.jobs.neuron_off_dryrun import VOCAB, tiny_tokenizer
from infra.pg import alwayson as A
from infra.pg import neurons_harvest as NH

REPO = pathlib.Path(__file__).resolve().parents[3]
SCRIPTS = REPO / "studies" / "alwayson" / "scripts"
N_BLOCKS, HIDDEN, WIDTH, LOOP_BLOCKS = 4, 64, 96, [1, 3]
N_PLANT, N_WINDOWS, LENGTH = 10, 40, 512
NAME = "model.layers.{}.mlp.down_proj.weight"
RULES = {"frac": 0.1, "k1": 10, "k2": 38, "a_line": 4, "a2_no_room_below": 8, "b1_margin": 2, "b2_band": [-0.1, 0.1], "jaccard_min": 0.6,
         "identity_tol": 1e-5, "identity_windows": 8, "range_ratio": 10.0, "n_rand": 100, "n_boot": 2000, "boot_seed": 0, "window_seed": 0,
         "split_permutation_seed": 0}


def tiny_model(planted: np.ndarray):
    import transformers as T
    cfg = T.Qwen3_5TextConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=WIDTH, num_hidden_layers=N_BLOCKS, num_attention_heads=4,
                              num_key_value_heads=2, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
                              linear_num_value_heads=4, max_position_embeddings=1024, pad_token_id=0, eos_token_id=2,
                              layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"])
    torch.manual_seed(0)
    model = T.Qwen3_5ForCausalLM(cfg)
    with torch.no_grad():
        model.model.embed_tokens.weight[:, 0] = 1.0
        for l, layer in enumerate(model.model.layers):
            mlp = layer.mlp
            for j, k in enumerate(planted[l]):
                for w in (mlp.gate_proj.weight, mlp.up_proj.weight):
                    w[k] = 0.0
                    w[k, 0] = 0.2 + 0.02 * j
                mlp.down_proj.weight[:, k] = 0.0
    return model.to(torch.bfloat16).eval()


def fake_corpus(tok, path: pathlib.Path):
    rng = np.random.default_rng(2)
    n_ids = [700] * 60 + [200] * 6
    order = rng.permutation(len(n_ids))
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i, j in enumerate(order):
            text = tok.decode(rng.integers(3, len(tok), n_ids[j]).tolist())
            f.write(json.dumps({"i": i, "shard": "dry", "band": 1, "text": text}) + "\n")


def verdict(bank, items, out, *extra) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / "verdict_alwayson.py"), "--run", str(bank), "--items", str(items), "--out", str(out), *extra],
                          capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rec = {}

    # 1 ---------------------------------------------------------------------------------------------------------------------
    rec["selfcheck"] = A.selfcheck()
    r = subprocess.run([sys.executable, "-c", "from infra.aws_pg.jobs.alwayson_qwen import ensure_qwen3_5; print('INSTALLED', ensure_qwen3_5())"],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0 and "INSTALLED False" in r.stdout, r.stdout + r.stderr
    print("PASS selfcheck; ensure_qwen3_5 finds transformers.models.qwen3_5 without importing transformers and installs nothing")

    # 2-4 -------------------------------------------------------------------------------------------------------------------
    rng = np.random.default_rng(1)
    planted = np.stack([rng.choice(np.arange(11, WIDTH), N_PLANT, replace=False) for _ in range(N_BLOCKS)])
    model, tok = tiny_model(planted), tiny_tokenizer(bos=False)
    mdir = out / "tiny_model"
    model.save_pretrained(mdir)
    tok.save_pretrained(mdir)
    docs = out / "corpus" / "docs.jsonl.gz"
    docs.parent.mkdir()
    fake_corpus(tok, docs)
    stored = A.stored_tensors(mdir, [NAME.format(b) for b in LOOP_BLOCKS])
    man = {}
    for b in LOOP_BLOCKS:
        free = sorted(set(range(WIDTH)) - set(planted[b].tolist()))
        sel = sorted(planted[b][5:].tolist() + [k for k in free if k <= 10][:2] + [k for k in free if k > 10][:1])
        man[str(b)] = {"name": NAME.format(b), "sha256": A.sha256_tensor(stored[NAME.format(b)], "stored"), "shape": [HIDDEN, WIDTH],
                       "selected_neurons": sel, "changed_values": len(sel) * HIDDEN}
    mpath = out / "inputs" / "frozen_weights_manifest.json"
    mpath.parent.mkdir()
    mpath.write_text(json.dumps(man, indent=2))
    sys.path.insert(0, str(SCRIPTS))
    import build_items as BI
    items = BI.build(mpath, {"n_blocks": N_BLOCKS, "width": WIDTH, "hidden": HIDDEN}, NAME, RULES, 8, 10, 2,
                     {"repo": "tiny-random-qwen3_5", "revision": None}, str(docs), {"repo": "dry", "commit": None, "path": None})
    ipath = out / "inputs" / "items.json"
    ipath.write_text(json.dumps(items, indent=1))
    print("PASS inputs: tiny model and tokenizer saved, fake corpus, manifest and items written:", json.dumps(items["counts"]))

    # 5 ---------------------------------------------------------------------------------------------------------------------
    import transformers
    bank = out / "bank"
    meta = {"dry_run": True, "transformers": transformers.__version__, "transformers_install_ran": False, "linear_attention": JOB.linear_attention_path()}
    m = JOB.run(model, tok, items, ipath, docs, mdir, bank, windows=N_WINDOWS, length=LENGTH, batch=8, meta=meta)
    z = np.load(bank / "abar.npz")
    st = A.sets(z["abar"], RULES["frac"])
    flat = {l * WIDTH + int(k) for l in range(N_BLOCKS) for k in planted[l]}
    known = {"A1": m["results"]["A1"] == 10, "A2": m["results"]["A2"] == 10,
             "T1 = planted": all(st["T1"][l].tolist() == sorted(planted[l].tolist()) for l in range(N_BLOCKS)),
             "T2 in planted": set(st["T2"].tolist()) <= flat, "C_norm in T1 = 0": m["results"]["C_norm"]["T1"] == 0,
             "counted gates pass": all(m["gates"][g]["pass"] for g in ("known_weights", "loop_set", "split_half", "identity")),
             "failing inputs fail": all(m["gates"][g]["failing_input"]["failed"] for g in ("known_weights", "loop_set", "split_half", "identity")),
             "convention stored": m["gates"]["known_weights"]["value"]["matched_convention"] == "stored",
             "identity exactly 0": m["gates"]["identity"]["value"] == 0.0, "range passes": m["gates"]["range"]["pass"],
             "docs 66, eligible 60": (m["windows"]["n_docs"], m["windows"]["n_eligible"]) == (66, 60),
             "66 windows forwarded": m["forwards"]["windows"] == N_WINDOWS + 2 * RULES["identity_windows"] + JOB.N_SAMPLE_WINDOWS,
             "hooked bf16 [8, 512, 96]": m["hooked"] == {"shape": [8, LENGTH, WIDTH], "dtype": "torch.bfloat16"},
             "samples": len((bank / "samples" / "windows.jsonl").read_text().splitlines()) == 1 + JOB.N_SAMPLE_WINDOWS}
    assert all(known.values()), known
    rec["job"] = {"known": known, "A1": m["results"]["A1"], "A2": m["results"]["A2"], "C_norm_T1": m["results"]["C_norm"]["T1"],
                  "split_min": m["gates"]["split_half"]["min"], "split_failing_min": m["gates"]["split_half"]["failing_input"]["min"],
                  "identity_failing": m["gates"]["identity"]["failing_input"]["value"], "range": m["gates"]["range"]["value"], "forwards": m["forwards"]}
    print("PASS job:", json.dumps({k: rec["job"][k] for k in ("A1", "A2", "C_norm_T1", "split_min", "split_failing_min", "identity_failing")}))

    # 6 ---------------------------------------------------------------------------------------------------------------------
    vout = out / "verdict"
    partial = out / "bank_partial"
    shutil.copytree(bank, partial)
    (partial / "abar.npz").unlink()
    r = verdict(partial, ipath, out / "verdict_partial")
    assert r.returncode == 4 and "ALWAYSON_BANK_INCOMPLETE" in r.stderr and not (out / "verdict_partial").exists(), (r.returncode, r.stdout + r.stderr)
    r = verdict(bank, ipath, vout)
    assert r.returncode == 0 and "VERDICT_ALWAYSON_OK" in r.stdout, (r.returncode, r.stdout + r.stderr)
    v = json.loads((vout / "verdict.json").read_text())
    assert v["rules"]["A1"]["verdict"] == "H_on not refuted" and v["rules"]["B1"]["verdict"] == "H_size refuted", v["rules"]
    rec["verdict"] = {"exit": r.returncode, "rules": {k: x["verdict"] for k, x in v["rules"].items()}, "failing_inputs": {}}
    print(r.stdout.strip())
    for mode, g in JOB_MODES.items():
        r = verdict(bank, ipath, vout, "--failing-input", mode)
        assert r.returncode == 1 and f"FAILING_INPUT {mode}: gate {g} failed, as it must" in r.stdout, (mode, r.returncode, r.stdout + r.stderr)
        rec["verdict"]["failing_inputs"][mode] = r.returncode
        print(f"PASS failing input {mode}: gate {g} failed, exit {r.returncode}")
    NH.dump(out / "dryrun.json", rec)
    print("ALWAYSON_DRYRUN_OK")


JOB_MODES = {"loop_shifted": "loop_set", "split_permuted": "split_half", "hook_up_proj": "identity", "known_shifted": "known_weights"}

if __name__ == "__main__":
    main()
