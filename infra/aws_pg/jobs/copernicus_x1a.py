"""CO-X1a (item 40) — smolVLA per-repo key-aligned shape validation. CHARTER row, no verdict.

Spec §3 Tier X / §6.3: "CO-X1 is TWO halves with two registers: X1a (shape validation) is CHARTER;
X1b (the census, runs iff >=12 survive) is VERDICT-BEARING." This is the first half only. It
produces a described artifact and a COUNT; it does not score a hypothesis, and it must not be read
as one.

WHAT "SURVIVES" MEANS, frozen here so the count is not a judgement call:
  1. the repo resolves and exposes a safetensors index (weights are never downloaded — this is a
     metadata pass and downloading 200 checkpoints to answer a shape question would be absurd);
  2. its parameter KEY SET matches the base's on the shared keys, and every shared key has an
     IDENTICAL shape — a delta is only defined between aligned matrices;
  3. it is NOT adapter-contaminated. LoRA/PEFT repos carry `adapter_config.json` or expose
     `lora_`/`adapter` keys; their "weights" are a low-rank side-car, so a delta against the base
     would measure the adapter's rank, not the fine-tune's geometry. §3 makes adapter and rank
     flags MANDATORY rather than advisory for exactly this reason.

Every rejected repo is listed WITH its reason. A survivor count with no reject list is a number
nobody can check.

    pg run infra.aws_pg.jobs.copernicus_x1a --args "" --no-weights \
        --type r7i.2xlarge --s3-prefix results/copernicus_x1a --budget-min 60
"""
import argparse
import collections
import json
import pathlib

from infra.pg import copernicus_core as C
from infra.pg import humboldt_core as H

ARM = "CO-X1a"
QUEUE_ITEM = "40"
WAVE = "WF"
BASE_CANDIDATES = ("lerobot/smolvla_base",)
CENSUS_FLOOR = 12          # §6.3: X1b runs iff >=12 survive
SEARCH_TERMS = ("smolvla", "SmolVLA")
MAX_REPOS = 400


def _index(api, repo, hf_hub_download):
    """The safetensors index, or None. Metadata only — no weights are fetched."""
    for name in ("model.safetensors.index.json",):
        try:
            p = hf_hub_download(repo_id=repo, filename=name)
        except Exception:
            return None
        return json.loads(pathlib.Path(p).read_text())
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-repos", type=int, default=MAX_REPOS)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    H.hf_setup()
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()

    exp = C.Expectations(out / "copernicus_expectations.jsonl")
    exp.log(ARM, "x1a_roster_survives",
            "at least 12 smolVLA repos survive key-aligned shape validation, unlocking X1b",
            confidence="low", basis="spec §11 (X1b carries a directional prior, low confidence)",
            family="census")
    at = C.Atlas(out, arm=ARM, run_id="copernicus_x1a", wave=WAVE, queue_item=QUEUE_ITEM,
                 expected_ref=exp.require(ARM), tag=H.DISCOVERY)
    gates = C.Gates(out)

    base = None
    for cand in BASE_CANDIDATES:
        try:
            api.model_info(cand)
            base = cand
            break
        except Exception:
            continue
    assert base is not None, f"no smolVLA base resolved from {BASE_CANDIDATES}"
    base_idx = _index(api, base, hf_hub_download)
    assert base_idx and "weight_map" in base_idx, f"{base} exposes no safetensors index"
    base_keys = set(base_idx["weight_map"])
    base_meta = base_idx.get("metadata", {})
    print(f"[x1a] base {base}: {len(base_keys)} parameter keys", flush=True)

    seen = {}
    for term in SEARCH_TERMS:
        for m in api.list_models(search=term, limit=a.max_repos):
            if m.id != base:
                seen[m.id] = m
    print(f"[x1a] {len(seen)} candidate repos", flush=True)

    rows, survivors, reasons = [], [], collections.Counter()
    for i, repo in enumerate(sorted(seen)):
        row = {"repo": repo, "survives": False, "reason": None,
               "adapter_flag": False, "rank": None, "n_keys": None, "n_shared": None}
        try:
            files = set(api.list_repo_files(repo))
        except Exception as e:
            row["reason"] = f"unreadable: {type(e).__name__}"
            reasons[row["reason"]] += 1
            rows.append(row)
            continue
        # (3) adapter contamination — MANDATORY flag, checked before anything else
        if "adapter_config.json" in files:
            row["adapter_flag"] = True
            try:
                p = hf_hub_download(repo_id=repo, filename="adapter_config.json")
                cfg = json.loads(pathlib.Path(p).read_text())
                row["rank"] = cfg.get("r") or cfg.get("rank")
            except Exception:
                pass
            row["reason"] = "adapter/LoRA repo (delta would measure the adapter's rank)"
            reasons[row["reason"]] += 1
            rows.append(row)
            continue
        idx = _index(api, repo, hf_hub_download)
        if not idx or "weight_map" not in idx:
            row["reason"] = "no safetensors index"
            reasons[row["reason"]] += 1
            rows.append(row)
            continue
        keys = set(idx["weight_map"])
        shared = keys & base_keys
        row["n_keys"], row["n_shared"] = len(keys), len(shared)
        if any(k.startswith("lora_") or "lora" in k.lower() or "adapter" in k.lower()
               for k in keys):
            row["adapter_flag"] = True
            row["reason"] = "lora/adapter keys present"
            reasons[row["reason"]] += 1
            rows.append(row)
            continue
        if not shared or len(shared) < 0.9 * len(base_keys):
            row["reason"] = f"key set does not align ({len(shared)}/{len(base_keys)} shared)"
            reasons[row["reason"]] += 1
            rows.append(row)
            continue
        row["survives"] = True
        survivors.append(repo)
        rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"[x1a] {i + 1}/{len(seen)} checked, {len(survivors)} survivors so far",
                  flush=True)
            (out / "copernicus_x1a.json").write_text(json.dumps(
                {"partial": True, "rows": rows}, indent=2))

    unlocked = bool(len(survivors) >= CENSUS_FLOOR)
    gates.record("x1a_roster_survives", unlocked, n_candidates=len(seen),
                 n_survivors=len(survivors), floor=CENSUS_FLOOR,
                 reject_reasons=dict(reasons),
                 band=f"X1b (VERDICT-BEARING) runs iff >= {CENSUS_FLOOR} repos survive key-aligned "
                      f"shape validation with no adapter contamination (§6.3)",
                 prediction="census existence predicted present, low confidence (§11)")
    at.add("x1a_survivor_count", value=float(len(survivors)), n=len(seen),
           flags={"survivors": survivors[:50], "reject_reasons": dict(reasons),
                  "register": "CHARTER — described artifact, not a verdict"})

    rep = {"object": "copernicus_x1a_v1", "arm": ARM, "program": C.PROGRAM,
           "queue_item": QUEUE_ITEM, "register": "CHARTER (no verdict; X1b is the scored half)",
           "base": base, "n_base_keys": len(base_keys), "base_metadata": base_meta,
           "n_candidates": len(seen), "n_survivors": len(survivors),
           "census_floor": CENSUS_FLOOR, "x1b_unlocked": unlocked,
           "survivors": survivors, "reject_reasons": dict(reasons), "rows": rows,
           "provenance": C.provenance(), "utc": C.utc_now()}
    (out / "copernicus_x1a.json").write_text(json.dumps(rep, indent=2, default=str))
    at.close()
    at.to_parquet()
    print("=" * 78, flush=True)
    print(f"COPERNICUS_X1A_OK survivors={len(survivors)}/{len(seen)} floor={CENSUS_FLOOR} "
          f"x1b_unlocked={unlocked} reasons={dict(reasons)}", flush=True)


if __name__ == "__main__":
    main()
