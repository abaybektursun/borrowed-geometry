"""BYTEGRAFT `hnetroom` (SPEC.md §11.3): does a dynamic-boundary model hold anything our byte models lack? About 1.5 GPU-h × f, no LLM.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_hnetroom --type g6e.2xlarge --budget-min 240 \
        --weights models--allenai--Bolmo-1B-Stage1,models--allenai--dolma2-tokenizer \
        --s3-prefix results/bytegraft/R1/hnetroom/1 --json --detach \
        --args " --out /work/out --bank-s3 s3://.../bank/season_1/ --board-s3 s3://.../board/ --code-file <stackedu shard> \
                 --chinese-file <parquet> --chinese-rev <sha>"

Models: `cartesia-ai/hnet_2stage_XL`, `allenai/Bolmo-7B-Stage1` and S. Five text classes of 10 MB each. The mix is a valid code for (x, z), read per step:

    P_mix(x, z) = P_B(z | x) · [ (1 − w) P_B(x) + w P_H(x) ]

One w per class, fit on half of the text's chunks, read on the other. H's byte y maps to B's id y + 4, and P_H of a B special is 0.

H-Net needs its own venv: `flash_attn` and `mamba_ssm` build from source, and its `.pt` files are pickles with no license field, so they run
on an instance only, as a child process under that venv. That process is this file with `--worker hnet`, so everything above `main` imports
only numpy and torch. Terms land in `<work>/terms/`, and the mix runs in the study venv.

Controls: `hnet_2stage_XL_chinese` on Chinese and `hnet_2stage_XL_code` on code (positive). A model mixed with itself gains 0 (identity). H read
on shuffled text gets w near 0 (failing input). A missing one stamps the read CANCELLED. Fail loud: no try/except that hides an error, no fallback.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import torch

HNET_REPO, HNET_REV = "https://github.com/goombalab/hnet", "3673fe1"
HNET_PINS = {"base": ("cartesia-ai/hnet_2stage_XL", "c56e23e0", "hnet_2stage_XL"), "chinese": ("cartesia-ai/hnet_2stage_XL_chinese", "01db28db", "hnet_2stage_XL_chinese"),
             "code": ("cartesia-ai/hnet_2stage_XL_code", "3787f873", "hnet_2stage_XL_code")}
HNET_VENV = "/opt/pg/venv-hnet"
PACKAGES = ["torch==2.8.*", "triton>=3.2.0", "einops", "optree", "regex", "omegaconf", "huggingface_hub", "numpy<2", "flash_attn==2.8.0.post2",     # H-Net's pyproject at that commit
            "mamba_ssm @ git+https://github.com/state-spaces/mamba.git@a6a1dae6efbf804c9944a0c2282b437deb4886d8",
            "causal_conv1d @ git+https://github.com/Dao-AILab/causal-conv1d.git@e940ead2fd962c56854455017541384909ca669f"]
CLASSES = ("ordinary", "perturbed", "chinese", "code", "cute")
CHUNK = 4096                # bytes per row of a class
TEXT_BYTES = 10_000_000     # §11.3
H_BATCH = 8
SEED = 20261105
PERTURB_SHARE = 0.05        # byte pairs swapped in ordinary text, seeded
W_GRID = np.linspace(0.0, 1.0, 101)
BOOT = 2000
WEIGHT_NEAR_ZERO = 0.05     # [I] "w near 0"
BOS_B, OFFSET_B, BOUNDARY = 1, 4, 260
BOS_H = 254


def chunks_of(text: bytes, chunk: int = CHUNK, total: int = TEXT_BYTES) -> np.ndarray:
    data = np.frombuffer(text[:total], dtype=np.uint8)
    n = len(data) // chunk
    assert n >= 2, f"{len(data)} bytes hold under 2 chunks"
    return data[:n * chunk].reshape(n, chunk).copy()


def perturb(rows: np.ndarray, seed: int = SEED, share: float = PERTURB_SHARE) -> np.ndarray:
    """Ordinary text with `share` of its byte pairs (0, 1), (2, 3), ... swapped. Pairs do not overlap, so the bytes stay. A named seed
    makes it one fixed class."""
    out = rows.copy()
    rng = np.random.default_rng(seed)
    r, c = np.nonzero(rng.random((rows.shape[0], rows.shape[1] // 2)) < share)
    out[r, 2 * c], out[r, 2 * c + 1] = rows[r, 2 * c + 1], rows[r, 2 * c]
    return out


def shuffled(rows: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Each chunk's bytes in a seeded order, for the failing input."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(r) for r in rows])


# ------------------------------------------------------------------------------------------------ the mix
def mix_bits(log_b: np.ndarray, log_h: np.ndarray, log_z: np.ndarray, w: float) -> np.ndarray:
    """Bits per byte of each chunk under P_mix. Logs are natural, per position, [chunks, positions]."""
    mixed = np.logaddexp(np.log1p(-w) + log_b if w < 1 else np.full_like(log_b, -np.inf), np.log(w) + log_h if w > 0 else np.full_like(log_h, -np.inf))
    return -(log_z + mixed).mean(1) / np.log(2)


def fit_w(log_b: np.ndarray, log_h: np.ndarray, log_z: np.ndarray) -> float:
    scores = [float(mix_bits(log_b, log_h, log_z, w).mean()) for w in W_GRID]
    return float(W_GRID[int(np.argmin(scores))])


def read_mix(log_b: np.ndarray, log_h: np.ndarray, log_z: np.ndarray) -> dict:
    """w on the even chunks, read on the odd ones. Gain is bits per byte saved against B alone, on the same chunks."""
    w = fit_w(log_b[::2], log_h[::2], log_z[::2])
    base = mix_bits(log_b[1::2], log_h[1::2], log_z[1::2], 0.0)
    mixed = mix_bits(log_b[1::2], log_h[1::2], log_z[1::2], w)
    gain = base - mixed
    picks = np.random.default_rng(SEED).integers(0, len(gain), (BOOT, len(gain)))
    draws = gain[picks].mean(1)
    lo, hi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
    return {"w": w, "bits_b": float(base.mean()), "bits_mix": float(mixed.mean()), "gain": float(gain.mean()), "lo": lo, "hi": hi, "adds": lo > 0}


def verdict(read: dict) -> dict:
    """§11.3's table and the three numbers. A missing control stamps the read CANCELLED."""
    s = read["S"]
    chinese, code = read["controls"]["chinese"], read["controls"]["code"]
    positive = chinese["gain"] > s["chinese"]["gain"] and code["gain"] > s["code"]["gain"]
    identity = abs(read["identity"]["gain"]) < 1e-9
    failing = read["shuffled"]["w"] <= WEIGHT_NEAR_ZERO
    both = all("bits_h" in s[c] and "bits_b" in s[c] for c in CLASSES)
    adds = [c for c in CLASSES if s[c]["adds"]]
    if adds:
        lesson, step = f"dynamic boundaries hold something new on {', '.join(adds)}", "those classes become W4's first skills"
    else:
        lesson = "no edge measured on these classes, by a mix that charges B's boundary bits at every w, so it reads low for H"
        step = "W4 turns to boundaries as rate, and to Cartesia's 3.67B model when public"
    stamp = "OK" if positive and identity and failing and both else "CANCELLED"
    return {"adds": adds, "lesson": lesson, "next": step, "positive_control": positive, "identity": identity, "failing_input": failing, "fit_both_sides": both, "stamp": stamp}


# ------------------------------------------------------------------------------------------------ H, under its own venv
def load_hnet(repo: str, folder: str, config_path: str):
    sys.path.insert(0, repo)
    from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig
    from hnet.models.mixer_seq import HNetForCausalLM
    from omegaconf import ListConfig
    config = json.loads(pathlib.Path(config_path).read_text())
    attn, ssm = AttnConfig(**config.pop("attn_cfg")), SSMConfig(**config.pop("ssm_cfg"))
    model = HNetForCausalLM(HNetConfig(**config, attn_cfg=attn, ssm_cfg=ssm), device="cuda", dtype=torch.bfloat16)
    files = [p for p in pathlib.Path(folder).iterdir() if p.suffix in (".pt", ".bin")]
    assert len(files) == 1, f"{folder} holds {files}"
    with torch.serialization.safe_globals([ListConfig]):
        model.load_state_dict(torch.load(files[0], map_location="cuda", weights_only=False))
    return model.eval()


def hnet_logp(model, rows: np.ndarray, true: np.ndarray) -> np.ndarray:
    """log P_H of each true next byte, at batch 8. `rows` is what H reads, and `true` what it is scored on."""
    out = []
    for at in range(0, len(rows), H_BATCH):
        ids = torch.tensor(np.concatenate([np.full((len(rows[at:at + H_BATCH]), 1), BOS_H, dtype=np.uint8), rows[at:at + H_BATCH]], 1).astype(np.int64), device="cuda")
        with torch.inference_mode():
            logits = model(ids).logits[:, :-1].float()
        target = torch.tensor(true[at:at + H_BATCH].astype(np.int64), device="cuda")
        out.append(torch.log_softmax(logits, -1).gather(2, target.unsqueeze(2)).squeeze(2).cpu().numpy())
    return np.concatenate(out)


def bigram_logp(rows: np.ndarray, true: np.ndarray, weight: float) -> np.ndarray:
    """The dry run's H: byte bigrams counted on `true`, read on `rows`. A larger `weight` is a sharper model."""
    counts = np.ones((256, 256), dtype=np.float64)
    np.add.at(counts, (true[:, :-1].ravel(), true[:, 1:].ravel()), weight)
    table = np.log(counts / counts.sum(1, keepdims=True))
    previous = np.concatenate([np.full((len(rows), 1), 32, dtype=rows.dtype), rows[:, :-1]], 1)
    return table[previous, true].astype(np.float32)


def worker(a) -> None:
    """Runs under H-Net's venv. One npz per class and model."""
    jobs = json.loads(pathlib.Path(a.jobs).read_text())
    models = {}
    for job in jobs:
        rows = np.load(job["text"])
        read = shuffled(rows) if job["shuffled"] else rows
        if a.fake:
            logp = bigram_logp(read, rows, 1.0 if job["model"] == "base" else 20.0)
        else:
            if job["model"] not in models:
                models[job["model"]] = load_hnet(a.repo, job["folder"], job["config"])
            logp = hnet_logp(models[job["model"]], read, rows)
        np.save(job["out"], logp)


def ensure_hnet(venv: str, repo: pathlib.Path) -> str:
    """H-Net's venv and its code at the pin, built on this instance."""
    if not repo.exists():
        subprocess.run(["git", "clone", HNET_REPO, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", HNET_REV], check=True)
    python = f"{venv}/bin/python"
    if not pathlib.Path(python).exists():
        subprocess.run(["python3", "-m", "venv", venv], check=True)
        subprocess.run([python, "-m", "pip", "install", "-q", "--upgrade", "pip", "setuptools", "wheel", "ninja", "packaging"], check=True)
        subprocess.run([python, "-m", "pip", "install", "-q", "torch==2.8.*"], check=True)
        subprocess.run([python, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    return python


# ------------------------------------------------------------------------------------------------ B, in the study venv
def bolmo_terms(model, rows: np.ndarray) -> tuple:
    """log P_B(x) and log P_B(z | x) of each true next byte, on the predictor's parse, batch 1, F32, as `joint`."""
    from infra.pg import bytegraft_score as Z
    log_x, log_z = [], []
    with torch.no_grad():
        for row in rows:
            ids = [BOS_B] + (row.astype(np.int64) + OFFSET_B).tolist() + [Z.NEWLINE_ID]
            x = torch.tensor([ids], device=model.device)
            z = Z.predictor_mask(model, x)
            n = rows.shape[1]
            logp = torch.log_softmax(model(x, boundary_mask=z, use_cache=False).logits[0, :n].float(), -1)
            at, byte, boundary = torch.arange(n, device=x.device), x[0, 1:n + 1], z[0, 1:n + 1].long()
            fused = logp[at, byte + BOUNDARY * boundary]
            marginal = torch.logaddexp(logp[at, byte], logp[at, byte + BOUNDARY])
            log_x.append(marginal.cpu().numpy())
            log_z.append((fused - marginal).cpu().numpy())
    return np.stack(log_x), np.stack(log_z)


def fetch_texts(a, work: pathlib.Path) -> dict:
    """The five classes as [chunks, CHUNK] byte arrays, on disk for the worker."""
    from infra.aws_pg.jobs.bytegraft_season import BOLMO_MIX, BOLMO_MIX_REV
    folder = work / "classes"
    folder.mkdir(parents=True, exist_ok=True)
    sets = {}
    bank = pathlib.Path(a.bank) if a.bank else work / "bank"

    def bank_text(name: str) -> bytes:
        from infra.pg.bytegraft_items import read_jsonl
        rows = read_jsonl(bank / name)
        return "\n".join(r["text"] for r in rows).encode("utf-8")

    sets["ordinary"] = chunks_of(bank_text("d_o.jsonl"), a.chunk, a.text_bytes)
    sets["cute"] = chunks_of(bank_text("d_c.jsonl"), a.chunk, a.text_bytes)
    sets["perturbed"] = perturb(sets["ordinary"])
    if a.fake_inputs:
        rows = json.loads(pathlib.Path(a.fake_inputs).read_text())
        sets["chinese"] = chunks_of(rows["chinese"].encode("utf-8"), a.chunk, a.text_bytes)
        sets["code"] = chunks_of(rows["code"].encode("utf-8"), a.chunk, a.text_bytes)
    else:
        import io

        import zstandard
        from datasets import load_dataset
        from huggingface_hub import hf_hub_download
        local = hf_hub_download(BOLMO_MIX, a.code_file, repo_type="dataset", revision=BOLMO_MIX_REV)
        with open(local, "rb") as f:
            lines = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8")
            sets["code"] = chunks_of("\n".join(json.loads(x)["text"] for x in lines).encode("utf-8"), a.chunk, a.text_bytes)
        data = load_dataset(a.chinese_repo, data_files=a.chinese_file, revision=a.chinese_rev, split="train", streaming=True)
        text, size = [], 0
        for r in data:
            text.append(r["text"])
            size += len(r["text"].encode("utf-8"))
            if size > a.text_bytes:
                break
        sets["chinese"] = chunks_of("\n".join(text).encode("utf-8"), a.chunk, a.text_bytes)
    paths = {}
    for name, rows in sets.items():
        paths[name] = folder / f"{name}.npy"
        np.save(paths[name], rows)
    return paths


def snapshots(work: pathlib.Path) -> dict:
    from huggingface_hub import snapshot_download
    return {name: snapshot_download(repo, revision=rev, local_dir=work / "hnet_ckpt" / name) for name, (repo, rev, _) in HNET_PINS.items()}


def h_jobs(paths: dict, terms: pathlib.Path, folders: dict, repo: pathlib.Path) -> list:
    def job(cls: str, model: str, shuffle: bool = False) -> dict:
        tag = f"h_{model}_{cls}{'_shuffled' if shuffle else ''}"
        return {"text": str(paths[cls]), "model": model, "shuffled": shuffle, "out": str(terms / f"{tag}.npy"), "folder": folders.get(model, ""), "config": str(repo / "configs" / f"{HNET_PINS[model][2]}.json")}
    return [job(c, "base") for c in CLASSES] + [job("chinese", "chinese"), job("code", "code"), job("ordinary", "base", True)]


def b_terms(a, paths: dict, terms: pathlib.Path) -> None:
    from infra.pg.bytegraft_kernel import load_core
    from infra.pg import bytegraft_models as M
    core = load_core(a.core)
    for name, key in (("S", "stage1_1b"), ("B7", "stage1_7b")):
        if a.fake_inputs and key == "stage1_7b":
            model = core.models.load("final_1b", device=a.device)
        else:
            if key == "stage1_7b":
                from huggingface_hub import snapshot_download
                pin = M.ROOM_PINS[key]
                local = snapshot_download(pin["repo"], revision=pin["revision"], cache_dir=os.environ["HF_HUB_CACHE"])
                pin["revision"] = pathlib.Path(local).name      # §3.1 pins it short, and the cache names it in full
            model = core.models.load(key, device=a.device)
        for cls, path in paths.items():
            log_x, log_z = bolmo_terms(model, np.load(path))
            np.save(terms / f"{name}_{cls}_x.npy", log_x)
            np.save(terms / f"{name}_{cls}_z.npy", log_z)
        del model
        core.free_gpu()


def read_all(terms: pathlib.Path) -> dict:
    def load(name: str) -> np.ndarray:
        return np.load(terms / f"{name}.npy")

    out = {}
    for b in ("S", "B7"):
        out[b] = {}
        for cls in CLASSES:
            log_x, log_z, log_h = load(f"{b}_{cls}_x"), load(f"{b}_{cls}_z"), load(f"h_base_{cls}")
            out[b][cls] = {**read_mix(log_x, log_h, log_z), "bits_h": float(-log_h[1::2].mean() / np.log(2))}
    x, z = load("S_chinese_x"), load("S_chinese_z")
    code_x, code_z = load("S_code_x"), load("S_code_z")
    ord_x, ord_z = load("S_ordinary_x"), load("S_ordinary_z")
    out["controls"] = {"chinese": read_mix(x, load("h_chinese_chinese"), z), "code": read_mix(code_x, load("h_code_code"), code_z)}
    out["identity"] = read_mix(ord_x, ord_x, ord_z)
    out["shuffled"] = read_mix(ord_x, load("h_base_ordinary_shuffled"), ord_z)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", default=None, help="hnet: run under H-Net's venv")
    ap.add_argument("--jobs", default=None)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default="/work/job")
    ap.add_argument("--bank-s3", default=None)
    ap.add_argument("--bank", default=None)
    ap.add_argument("--board-s3", default=None)
    ap.add_argument("--core", default="real")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--code-file", default=None, help="one StackEdu shard of bolmo_mix, named at pre-registration 1")
    ap.add_argument("--chinese-repo", default="opencsg/Fineweb-Edu-Chinese-V2.1")
    ap.add_argument("--chinese-file", default=None, help="named at pre-registration 1")
    ap.add_argument("--chinese-rev", default=None, help="named at pre-registration 1")
    ap.add_argument("--fake-inputs", default=None, help="a dry run's JSON with `chinese` and `code` text, and no H-Net venv")
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--text-bytes", type=int, default=TEXT_BYTES)
    a = ap.parse_args()
    if a.worker:
        worker(a)
        return
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing (the worker child above is part of this job)
    from infra.aws_pg.jobs import bytegraft_bank as J
    work, out = pathlib.Path(a.work), pathlib.Path(a.out)
    terms = work / "terms"
    for d in (work, out, terms):
        d.mkdir(parents=True, exist_ok=True)
    if a.bank_s3:
        J.s3("sync", a.bank_s3.rstrip("/") + "/", str(work / "bank"), "--exclude", "*", "--include", "d_o.jsonl", "--include", "d_c.jsonl")
    if not a.fake_inputs:
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    paths = fetch_texts(a, work)
    repo = work / "hnet"
    python, folders = sys.executable, {}
    if not a.fake_inputs:
        python = ensure_hnet(HNET_VENV, repo)
        folders = snapshots(work)
    jobs = work / "h_jobs.json"
    jobs.write_text(json.dumps(h_jobs(paths, terms, folders, repo)))
    argv = [python, str(pathlib.Path(__file__).resolve()), "--worker", "hnet", "--jobs", str(jobs), "--repo", str(repo)] + (["--fake"] if a.fake_inputs else [])
    subprocess.run(argv, check=True)
    b_terms(a, paths, terms)
    read = read_all(terms)
    read["verdict"] = verdict(read)
    (out / "hnetroom.json").write_text(json.dumps(read, indent=1, sort_keys=True))
    (out / "LESSONS.md").write_text(f"# H-Net room test\n\n{read['verdict']['stamp']}. {read['verdict']['lesson']}. Next: {read['verdict']['next']}.\n")
    (out / "metrics.json").write_text(json.dumps({"job": "hnetroom", "status": "finished", **read["verdict"]}, indent=1))
    if a.board_s3:
        J.s3("cp", str(out / "hnetroom.json"), f"{a.board_s3.rstrip('/')}/rounds/R1/hnetroom.json")
    print("BYTEGRAFT_HNETROOM_OK")


if __name__ == "__main__":
    if "--worker" not in sys.argv:
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
