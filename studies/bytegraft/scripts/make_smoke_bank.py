"""A throwaway item-set folder for coordination tests, bank/season_0: smoke words only, which no science set can hold. Never used for a claim.

    python studies/bytegraft/scripts/make_smoke_bank.py <cutestyle dir> <out dir>
"""
import hashlib
import io
import json
import pathlib
import shutil
import sys

import zstandard

from infra.pg import bytegraft_items as I

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
(out / "scorer").mkdir(parents=True, exist_ok=True)
items = I.load_smoke(25)
idx = lambda x: int(x["id"].rsplit(":", 1)[1])
dev = [x for x in items if idx(x) < 12]
check = [x for x in items if idx(x) >= 12]
probe = [x for x in dev if idx(x) < 3]
I.write_set(out / "dev.jsonl", dev)
stories = (src / "train_sentences.txt").read_text().split("\n")
ordinary = [{"id": f"smoke:ordinary:{i:04d}", "task": "ordinary", "word_or_sentence": "", "context": " ".join(stories[900 + 8 * i:908 + 8 * i]),
             "gold": "", "word_rank": None, "stratum": "ordinary"} for i in range(8)]
I.write_set(out / "probe.jsonl", probe + ordinary)
I.write_set(out / "guard_proxy.jsonl", [x for x in dev if idx(x) < 2])
I.write_set(out / "scorer" / "check_r0.jsonl", check)
text = zstandard.ZstdDecompressor().stream_reader(io.BytesIO((src / "head.zst").read_bytes())).read(400000).decode("utf-8", "ignore")
docs = [json.loads(line) for line in text.split("\n")[:-1] if line.startswith("{") and line.endswith("}")]
with open(out / "d_c.jsonl", "w") as f:
    for d in docs[:1500]:
        f.write(json.dumps({"id": d["id"], "text": d["text"]}) + "\n")
sentences = (src / "train_sentences.txt").read_text().split("\n")[:800]
with open(out / "d_o.jsonl", "w") as f:
    for i in range(0, 800, 8):
        f.write(json.dumps({"id": f"o{i}", "text": " ".join(sentences[i:i + 8])}) + "\n")
shutil.copyfile(src / "train_words.txt", out / "train_words.txt")
shutil.copyfile(src / "train_rand_words.txt", out / "train_rand_words.txt")
(out / "vocab.txt").write_text("\n".join(I.SMOKE_VOCAB) + "\n")
files = ["dev.jsonl", "probe.jsonl", "guard_proxy.jsonl", "d_c.jsonl", "d_o.jsonl", "train_words.txt", "train_rand_words.txt", "vocab.txt"]
(out / "manifest.json").write_text(json.dumps({n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in files}, indent=1))
print(len(dev), len(check), len(probe), len(docs))
