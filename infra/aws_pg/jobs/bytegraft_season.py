"""BYTEGRAFT item-set build for one set of rounds (SPEC.md §3.4, §3.6, §5.5, §9.2). Runs on an instance with profile
`pg-bytegraft-seal-profile`, the one place that holds the item-set seed and writes the held-out bucket.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_season --type r7i.xlarge --budget-min 120 --profile pg-bytegraft-seal-profile \
        --s3-prefix results/bytegraft/season_build/1/1 --json --detach \
        --args " --out /work/out --season 1 --sources-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/sources/ \
                 --bank-target s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/ \
                 --sealed-target s3://pg-bytegraft-sealed-769063704696/season_1/ --dataset-pins <alias>=<sha>,<alias>=<sha> \
                 --stories-revision <sha> --d-o-file <path>"

Writes `dev`, `probe`, `guard_proxy`, D_c, D_o and the word lists to the item-set folder target, hashed in `manifest.json`, each round's `check` and
the held-out guards to `scorer/` under it, and `sealed` to the held-out target. Item-set seed: SSM `/pg-lineage/bytegraft/season-seed`, read in
this process. An editor instance gets a prepared `check` file through `--check-s3` and no seed, so it has no way to derive held-out words.

`--out` is synced to S3 and holds counts and hashes only: no word, sentence or seed reaches it, or stdout. The dry run scans both.
Fail loud: no try/except that hides an error, no fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess

from infra.aws_pg.jobs import bytegraft_bank as J
from infra.pg import bytegraft_fold as O
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_score as Z

SEED_PARAM = "/pg-lineage/bytegraft/season-seed"
STORIES = 40_000            # stories read from TinyStories `train`; 4 sets of rounds use 6,400 sentences (NOTES_core item 9)
D_O_WINDOW = 512            # bytes per D_o row, so one long page cannot fill a batch. 8 rows of 2,048 would not fit beside the teachers on an L40S
D_O_ROWS = 20_000
BOLMO_MIX = "allenai/bolmo_mix"
BOLMO_MIX_REV = "5ce37de09e1e755396e720eec16a8c7d3820e2ad"
D_C_FILE = "data/cute_style_character/shard_00000000.jsonl.zst"
EXECUTE = ("benjamin/execute", "8b1170d")
CUTE_REPO = "https://github.com/Leukas/CUTE"
CUTE_COMMIT = "4238eaa301abb698d8850f42297564362d4e9032"
ANSWER = 'Answer: "'


def read_seed(a) -> str:
    """From SSM with decryption, or a plain file for a dry run. Never printed or written."""
    if a.seed_file:
        return pathlib.Path(a.seed_file).read_text().strip()
    seed = subprocess.run(["aws", "ssm", "get-parameter", "--name", a.seed_param, "--with-decryption", "--query", "Parameter.Value", "--output", "text",
                           "--region", J.REGION], check=True, capture_output=True, text=True).stdout.strip()
    assert seed, "empty item-set seed"
    return seed


def parse_pins(value: str) -> dict:
    """`--dataset-pins`, OLMES task alias to dataset revision: JSON when the value starts with `{`, else the plain form
    `alias=sha,alias=sha`. The plain form exists because the launcher passes `--args` through a shell, which strips JSON quotes
    (HANDOFF §8). A part that is not alias=sha, or an alias named twice, raises."""
    if value.startswith("{"):
        return json.loads(value)
    pins = {}
    for part in value.split(","):
        alias, sep, sha = part.partition("=")
        if not (sep and alias and sha) or alias in pins:
            raise ValueError(f"--dataset-pins: {part!r} in {value!r} is not alias=sha, or repeats an alias")
        pins[alias] = sha
    return pins


def sources_of(folder: pathlib.Path) -> dict:
    return {"unigram": folder / "unigram_freq.csv", "alpha": folder / "words_alpha.txt", "train_words": folder / "train_words.txt",
            "train_rand": folder / "train_rand_words.txt", "cute_data": folder / "cute_data", "train_sentences": folder / "train_sentences.txt"}


def cute_tsv(dest: pathlib.Path) -> None:
    """The generators' TSV files at the pin, into `cute_data/`."""
    repo = dest.parent / "cute_repo"
    subprocess.run(["git", "clone", "--quiet", "--no-checkout", CUTE_REPO, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--quiet", CUTE_COMMIT, "--", "data"], check=True)
    dest.mkdir()
    for path in sorted((repo / "data").glob("*.tsv")):
        shutil.copyfile(path, dest / path.name)
    assert len(list(dest.iterdir())) == 21, "CUTE TSV count"


def hub_inputs(a) -> dict:
    """Published rows, EXECUTE rows, TinyStories texts, D_c, D_o and the retained documents, all at their pins."""
    import io

    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()    # before anything imports datasets, which reads the offline flag at import

    import zstandard
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    def jsonl_zst(path: str) -> list:
        local = hf_hub_download(BOLMO_MIX, path, repo_type="dataset", revision=BOLMO_MIX_REV)
        with open(local, "rb") as f:
            text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8")
            return [json.loads(line) for line in text]

    cute = load_dataset("leukas/cute", revision=Z.CUTE_REVISION)
    published = [{"split": split, "prompt": r["prompt"], "answer": r["answer"]} for split in cute for r in cute[split]]
    english = load_dataset(EXECUTE[0], split="eng", revision=EXECUTE[1])
    stories = load_dataset("roneneldan/TinyStories", revision=a.stories_revision, split=f"train[:{STORIES}]")
    pins = parse_pins(a.dataset_pins)
    return {"published": published, "execute": [dict(r) for r in english], "stories": [r["text"] for r in stories], "d_c": jsonl_zst(D_C_FILE), "d_o": jsonl_zst(a.d_o_file),
            "retained": {name: O.load_docs(name, pins) for name in O.RETAINED}, "pins": pins}


def fake_inputs(path: pathlib.Path) -> dict:
    data = json.loads(path.read_text())
    docs = {name: [{"subtask": d["subtask"], "primary": "acc_raw", "group": [FakeInstance(d, i) for i in range(2)]} for d in rows] for name, rows in data["retained"].items()}
    return {**data, "retained": docs, "pins": {}}


class FakeInstance:
    def __init__(self, doc: dict, idx: int):
        self.idx, self.label = idx, 0
        self.request = type("Request", (), {"context": doc["context"], "continuation": doc["gold"]})


def d_c_rows(rows: list) -> list:
    """D_c as {"id", "text"}. A document with no answer marker is an instrument fault."""
    assert all(ANSWER in r["text"] for r in rows), "a D_c document has no answer marker"
    return [{"id": str(r["id"]), "text": r["text"]} for r in rows]


def d_o_rows(rows: list) -> list:
    """D_o as {"id", "text"}, one window per document, cut on a UTF-8 boundary."""
    out = []
    for r in rows[:D_O_ROWS]:
        text = r["text"].encode("utf-8")[:D_O_WINDOW].decode("utf-8", errors="ignore")
        if len(text) > 16:
            out.append({"id": str(r["id"]), "text": text})
    return out


def write_rows(path: pathlib.Path, rows: list) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def put(source: pathlib.Path, target: str) -> None:
    if target.startswith("s3://"):
        J.s3("sync", str(source), target.rstrip("/") + "/")
    else:
        shutil.copytree(source, target, dirs_exist_ok=True)


def get(source: str, dest: pathlib.Path) -> None:
    """One file from S3 or a local folder."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.startswith("s3://"):
        J.s3("cp", source, str(dest))
    else:
        shutil.copyfile(source, dest)


def spend_all(pool: dict, season: int, target: str, work: pathlib.Path) -> dict:
    """The pool minus the probe and every earlier set of rounds. Their spent lists sit in the held-out bucket."""
    root = target.rstrip("/").rsplit("/", 1)[0]
    for k in range(1, season):
        path = work / "spent" / f"season_{k}.json"
        get(f"{root}/season_{k}/spent.json", path)
        pool = I.spend(pool, path)
    return pool


def probe_for(a, seed: str, pool: dict, inputs: dict, work: pathlib.Path) -> dict:
    """§3.4: drawn once, with the first set of rounds, and read by every set of rounds. Its words leave the pool."""
    spent = work / "probe_spent.json"
    if a.season == 1:
        passages = [r["text"] for r in d_o_rows(inputs["d_o"])[:I.PROBE_PASSAGES]]
        I.build_probe(seed, pool, passages, work)
    else:
        root = a.bank_target.rstrip("/").rsplit("/", 1)[0]
        get(f"{root}/season_1/probe.jsonl", work / "bank" / "probe.jsonl")
        get(f"{a.sealed_target.rstrip('/').rsplit('/', 1)[0]}/season_1/probe_spent.json", spent)
    return I.spend(pool, spent)


def guard_sets(work: pathlib.Path, docs: dict) -> None:
    """`guard_proxy.jsonl` for the kernel, and Lambada by `decode` on the same documents as the `fold` reads (§3.6)."""
    reads = {name: I.guard_reads(I.guard_permutation(name, O.subtasks(d))) for name, d in docs.items()}
    items = [O.as_item(name, i, docs[name][i], "guard_proxy") for name in docs for i in reads[name]["guard_proxy"]]
    I.write_set(work / "bank" / "guard_proxy.jsonl", items)
    lam = O.RETAINED[-1]
    I.write_set(work / "scorer" / "lambada_round.jsonl", [O.as_item(lam, i, docs[lam][i], "lambada_round") for i in reads[lam]["round"]])
    I.write_set(work / "sealed" / "lambada_sealed.jsonl", [O.as_item(lam, i, docs[lam][i], "lambada_sealed") for i in reads[lam]["sealed"]])


def build(a, seed: str) -> dict:
    work = pathlib.Path(a.work) / "season"
    if work.exists():
        shutil.rmtree(work)
    (work / "bank").mkdir(parents=True)
    sources = pathlib.Path(a.work) / "sources"
    if a.sources_s3:
        J.s3("sync", a.sources_s3.rstrip("/") + "/", str(sources))
    else:
        shutil.copytree(a.sources, sources, dirs_exist_ok=True)
    if not a.fake:
        cute_tsv(sources / "cute_data")
    inputs = fake_inputs(sources / "fake_inputs.json") if a.fake else hub_inputs(a)
    named = sources_of(sources)
    pool = I.build_pool(named, inputs["stories"])
    counts = pool["counts"]
    pool["execute"] = inputs["execute"]
    pool = probe_for(a, seed, pool, inputs, work)
    pool = spend_all(pool, a.season, a.sealed_target, work)
    pool.update(published=inputs["published"], guard_docs={name: O.subtasks(d) for name, d in inputs["retained"].items()})
    built = I.build_season(a.season, seed, pool, work)
    guard_sets(work, inputs["retained"])
    (work / "bank" / "guard_proxy.json").unlink()
    write_rows(work / "bank" / "d_c.jsonl", d_c_rows(inputs["d_c"]))
    write_rows(work / "bank" / "d_o.jsonl", d_o_rows(inputs["d_o"]))
    (work / "bank" / "vocab.txt").write_text("\n".join(pool["vocab"]) + "\n")
    shutil.copyfile(named["train_words"], work / "bank" / "train_words.txt")
    shutil.copyfile(named["train_rand"], work / "bank" / "train_rand_words.txt")
    (work / "scorer" / "revisions.json").write_text(json.dumps({O.CUTE: Z.CUTE_REVISION, **inputs["pins"]}, sort_keys=True))
    shutil.move(work / "sealed" / "spent.json", work / "spent.json")
    return {"work": work, "counts": counts, "manifest": built}


def manifest(work: pathlib.Path) -> dict:
    """{file: sha256} for each file of the item-set folder, the form `bytegraft_editor.fetch_bank` checks."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((work / "bank").iterdir()) if p.is_file()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/job")
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--seed-param", default=SEED_PARAM)
    ap.add_argument("--seed-file", default=None, help="a dry run's seed, in place of SSM")
    ap.add_argument("--sources-s3", default=None, help="the pinned word lists and cute_data/")
    ap.add_argument("--sources", default=None, help="a local folder, for a dry run")
    ap.add_argument("--bank-target", required=True, help="s3://.../results/bytegraft/bank/season_<k>/, or a local folder")
    ap.add_argument("--sealed-target", required=True, help="s3://pg-bytegraft-sealed-769063704696/season_<k>/, or a local folder")
    ap.add_argument("--stories-revision", default=None, help="TinyStories pin, set at pre-registration 1")
    ap.add_argument("--d-o-file", default=None, help="the named ordinary shard of bolmo_mix, set at pre-registration 1")
    ap.add_argument("--dataset-pins", default="{}", help="OLMES task alias to dataset revision: alias=sha,alias=sha, or JSON")
    ap.add_argument("--fake", action="store_true", help="no hub, no OLMES: inputs from <sources>/fake_inputs.json")
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seed = read_seed(a)
    done = build(a, seed)
    work = done["work"]
    files = manifest(work)
    (work / "bank" / "manifest.json").write_text(json.dumps(files, indent=1, sort_keys=True))
    put(work / "bank", a.bank_target)
    put(work / "scorer", a.bank_target.rstrip("/") + "/scorer")
    sealed = sorted(p.name for p in (work / "sealed").iterdir())
    shutil.copyfile(work / "spent.json", work / "sealed" / "spent.json")
    if (work / "probe_spent.json").exists():
        shutil.copyfile(work / "probe_spent.json", work / "sealed" / "probe_spent.json")
    put(work / "sealed", a.sealed_target)
    shutil.rmtree(work)
    (out / "metrics.json").write_text(json.dumps({"job": "season", "season": a.season, "status": "finished", "pool_counts": done["counts"], "pool_size": done["manifest"]["pool_size"],
                                                  "bank_files": sorted(files), "bank_sha256": files, "sealed_files": sealed}, indent=1, sort_keys=True))
    print("BYTEGRAFT_SEASON_OK", a.season)


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
