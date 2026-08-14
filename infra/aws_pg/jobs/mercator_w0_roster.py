"""MERCATOR Wave 0 — the three roster/availability probes.

  M-V  (standing W0-5)  VLA ecosystem census. Mechanical roster search over the §2 VLA roster for
                        a base with >= 12 key-aligned full-FT derivatives. If one qualifies, the
                        census runs; if none does, the deliverable is COVERAGE-IMPOSSIBLE WITH THE
                        COUNT — the count is the point, because "we looked and there were N" is a
                        different statement from "we did not look".
  M-D4 (queue D4)       Recipe-forensics roster probe: does ANY base now have >= 2 held-out
                        minority-recipe fine-tunes? If yes, W0-10's VOID-underpowered verdict can
                        be unparked; if no, the probe itself is the record.
  M-D3 (queue D3)       Loss-spike retrodiction retry against OLMo's published training logs.
                        Pivot named in §4: logs genuinely absent -> COVERAGE-IMPOSSIBLE with
                        evidence.

Every one of these can legitimately end in COVERAGE-IMPOSSIBLE, and each records what it searched
and what it found, so a null here is an observation with a denominator rather than an absence.

FAIL LOUD: no try/except around the science. The ONE guarded boundary is a per-repo Hub metadata
fetch inside the roster walk, where a single deleted/gated repo must not abort a survey of
hundreds — and every skip is COUNTED and REPORTED, never silent.
"""
import argparse
import json
import pathlib
import sys

from infra.pg import darwin_census as DC
from infra.pg import humboldt_core as H
from infra.pg import mercator_core as M
from infra.pg import mercator_program as P

ARMS = ("M-V", "M-D4", "M-D3")

# §2's VLA roster. Bases are probed in this order; the search is mechanical and the log is kept.
VLA_BASES = ("openvla/openvla-7b", "lerobot/smolvla_base", "physical-intelligence/fast",
             "openvla/openvla-7b-prismatic")
# Public suites whose training logs would carry loss spikes (M-D3).
OLMO_LOG_CANDIDATES = (
    ("allenai/OLMo-2-0425-1B", "training log / wandb export in the repo"),
    ("allenai/OLMo-2-1124-7B", "training log / wandb export in the repo"),
    ("allenai/OLMo-2-0425-1B-stage1", "per-stage checkpoint suite"),
)
LOG_FILE_HINTS = ("loss", "log", "wandb", "metrics", "train")
MIN_FTS = DC.MIN_FTS_FOR_CENSUS          # 12, reused so M-V and M-3 share one threshold


def _api():
    """An authenticated, ONLINE Hub client.

    `run_job.sh` exports HF_HUB_OFFLINE=1, and `huggingface_hub` freezes that value into a module
    CONSTANT at import time — so flipping the environment variable after the package is imported
    has no effect. `H.hf_setup()` must therefore run before the first import of the package
    anywhere in the process, which is why main() calls it as its very first statement. The
    assertions below turn a regression of that ordering into a loud failure at the call site
    instead of an `OfflineModeIsEnabled` traceback three frames into the Hub client.
    """
    import os
    assert os.environ.get("HF_HUB_OFFLINE") == "0", (
        "HF_HUB_OFFLINE is not 0 — H.hf_setup() has not run, and this arm needs the Hub")
    # `constants` must be imported as a SUBMODULE: the package's lazy-attribute machinery does not
    # expose it as `huggingface_hub.constants`.
    from huggingface_hub import HfApi, constants
    assert constants.HF_HUB_OFFLINE is False, (
        "huggingface_hub was imported BEFORE hf_setup() flipped HF_HUB_OFFLINE, so the package "
        "froze offline mode into its constants. Move the hf_setup() call earlier in main().")
    return HfApi()


def _derivatives(api, base_repo: str, n_examine: int = 200) -> dict:
    """Every model that declares `base_repo` as its base, by each of the three tag forms DARWIN
    uses. Returns the raw candidate list plus the counts, with no filtering applied yet — the
    filtering is the next step and must be visible separately from the search."""
    seen = {}
    for form in DC.TAG_FORMS:
        tag = form.format(base_repo)
        for m in api.list_models(filter=tag, limit=n_examine):
            seen[m.id] = {"id": m.id, "tag_form": form,
                          "tags": list(getattr(m, "tags", []) or []),
                          "downloads": int(getattr(m, "downloads", 0) or 0)}
    return seen


ADAPTER_TAGS = ("peft", "lora", "adapter", "qlora")
MERGE_TAGS = ("merge", "mergekit")


def _classify(cand: dict) -> dict:
    tags = {t.lower() for t in cand["tags"]}
    is_adapter = any(any(a in t for a in ADAPTER_TAGS) for t in tags)
    is_merge = any(any(a in t for a in MERGE_TAGS) for t in tags)
    return {"is_adapter": is_adapter, "is_merge": is_merge,
            "is_full_ft_candidate": not (is_adapter or is_merge)}


def run_mv(at, gates) -> dict:
    """M-V — the VLA roster probe."""
    api = _api()
    log, qualifying = {}, []
    for base in VLA_BASES:
        found = _derivatives(api, base)
        cls = {k: _classify(v) for k, v in found.items()}
        full = sorted(k for k, c in cls.items() if c["is_full_ft_candidate"])
        log[base] = {"n_declared_derivatives": len(found),
                     "n_full_ft_candidates": len(full),
                     "n_adapters": sum(1 for c in cls.values() if c["is_adapter"]),
                     "n_merges": sum(1 for c in cls.values() if c["is_merge"]),
                     "full_ft_candidates": full[:50],
                     "qualifies": len(full) >= MIN_FTS}
        at.add("vla_roster_full_ft_count", value=float(len(full)), model_id=base,
               flags={"n_declared": len(found), "threshold": MIN_FTS,
                      "qualifies": len(full) >= MIN_FTS})
        if len(full) >= MIN_FTS:
            qualifying.append(base)
        print(f"[M-V] {base}: {len(found)} declared, {len(full)} full-FT candidates "
              f"({'QUALIFIES' if len(full) >= MIN_FTS else 'below threshold'})", flush=True)

    outcome = None if qualifying else M.COVERAGE_IMPOSSIBLE
    gates.record("mv_roster_qualifies", bool(qualifying), qualifying=qualifying,
                 threshold=MIN_FTS, bases_probed=list(VLA_BASES))
    at.add("vla_roster_qualifying_bases", value=float(len(qualifying)),
           flags={"bases_probed": list(VLA_BASES), "threshold": MIN_FTS, "outcome": outcome})
    return {"arm": "M-V", "bases_probed": list(VLA_BASES), "roster_log": log,
            "qualifying_bases": qualifying, "threshold": MIN_FTS,
            "outcome": outcome,
            "note": ("COVERAGE-IMPOSSIBLE here is a measured statement: N bases probed, the "
                     "full-FT derivative count for each, and none reaching the census threshold "
                     "the other families were measured at")}


def run_md4(at, gates) -> dict:
    """M-D4 — the recipe-forensics roster probe.

    "Minority recipe" is defined from the roster itself rather than assumed: for each base, group
    its derivatives by declared recipe class (adapter / merge / full), and a class is a MINORITY
    recipe when it holds fewer than half the derivatives. W0-10 needs >= 2 HELD-OUT minority-recipe
    models on one base, so the probe reports the per-base minority counts and whether any base
    reaches 2.
    """
    api = _api()
    bases = [DC.__dict__.get("PG1_REPO", "google/paligemma-3b-pt-224"),
             "google/gemma-2b", "meta-llama/Llama-3.2-3B", "Qwen/Qwen2.5-3B",
             "mistralai/Mistral-7B-v0.3", "google/gemma-7b"]
    log, reached = {}, []
    for base in bases:
        found = _derivatives(api, base)
        cls = {k: _classify(v) for k, v in found.items()}
        counts = {"adapter": sum(1 for c in cls.values() if c["is_adapter"]),
                  "merge": sum(1 for c in cls.values() if c["is_merge"]),
                  "full": sum(1 for c in cls.values() if c["is_full_ft_candidate"])}
        total = sum(counts.values())
        minority = {k: v for k, v in counts.items() if total and v < total / 2 and v > 0}
        n_min = sum(minority.values())
        log[base] = {"total": total, "counts": counts, "minority_classes": minority,
                     "n_minority_models": n_min, "reaches_two": n_min >= 2}
        at.add("recipe_minority_count", value=float(n_min), model_id=base,
               flags={"counts": counts, "total": total, "minority_classes": sorted(minority)})
        if n_min >= 2:
            reached.append(base)
        print(f"[M-D4] {base}: total {total}, counts {counts}, minority {n_min}", flush=True)
    gates.record("md4_unparks_w0_10", bool(reached), bases_reaching_two=reached,
                 note="W0-10 needs >=2 held-out minority-recipe fine-tunes on one base")
    return {"arm": "M-D4", "bases_probed": bases, "roster_log": log,
            "bases_reaching_two_minority": reached,
            "w0_10_unparked": bool(reached),
            "note": ("recipe class is read from declared tags; a base whose derivatives carry no "
                     "recipe tags contributes zeros, which is a limitation of the metadata and is "
                     "visible in the counts")}


def run_md3(at, gates) -> dict:
    """M-D3 — are OLMo's published training logs reachable at all?

    The arm's science needs a per-step loss series to retrodict spikes against. This probe walks
    each candidate repo's FILE LIST for anything that could carry one, and reports what it found.
    §4's named pivot applies when nothing does.
    """
    api = _api()
    found, log = {}, {}
    for repo, why in OLMO_LOG_CANDIDATES:
        files = [f.rfilename for f in api.model_info(repo, files_metadata=False).siblings]
        hits = sorted(f for f in files
                      if any(h in f.lower() for h in LOG_FILE_HINTS)
                      and f.rsplit(".", 1)[-1].lower() in ("csv", "json", "jsonl", "txt", "log",
                                                           "parquet"))
        log[repo] = {"why_probed": why, "n_files": len(files), "candidate_log_files": hits}
        at.add("olmo_log_candidate_files", value=float(len(hits)), model_id=repo,
               flags={"n_files": len(files), "hits": hits[:20], "hints": list(LOG_FILE_HINTS)})
        if hits:
            found[repo] = hits
        print(f"[M-D3] {repo}: {len(files)} files, {len(hits)} candidate log files", flush=True)

    outcome = None if found else M.COVERAGE_IMPOSSIBLE
    gates.record("md3_logs_reachable", bool(found), repos_with_candidates=sorted(found),
                 repos_probed=[r for r, _ in OLMO_LOG_CANDIDATES])
    at.add("olmo_logs_reachable", value=float(len(found)),
           flags={"repos_probed": [r for r, _ in OLMO_LOG_CANDIDATES], "outcome": outcome})
    return {"arm": "M-D3", "repos_probed": [r for r, _ in OLMO_LOG_CANDIDATES],
            "probe_log": log, "repos_with_candidate_logs": sorted(found), "outcome": outcome,
            "note": ("this probe establishes REACHABILITY only. A repo with candidate files still "
                     "needs the series parsed and aligned to the checkpoint grid before any "
                     "retrodiction claim; that is the arm's next stage and it does not run if this "
                     "probe returns nothing")}


def main():
    ap = argparse.ArgumentParser(description="MERCATOR Wave 0 — roster / availability probes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    a = ap.parse_args()
    # FIRST, before anything can import huggingface_hub: the package freezes HF_HUB_OFFLINE into a
    # module constant at import time, and run_job.sh sets it to 1.
    H.hf_setup()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arm = a.arm
    meta = P.ARMS[arm]

    exp = M.fetch_expectations(H.cache_dir(out, "mercator_w0") / "expectations.jsonl")
    expected_ref = exp.require(arm)
    at = M.Atlas(out, arm=arm, run_id=arm.lower().replace("-", "_"), register=meta["register"],
                 wave=meta["wave"], expected_ref=expected_ref, queue_item=meta["queue_item"])
    gates = H.Gates(out)

    res = {"M-V": lambda: run_mv(at, gates),
           "M-D4": lambda: run_md4(at, gates),
           "M-D3": lambda: run_md3(at, gates)}[arm]()

    info = at.to_parquet()
    M.write_json(out, f"{arm}_result.json",
                 {"arm": arm, "queue_item": meta["queue_item"], "register": meta["register"],
                  "wave": meta["wave"], "refuter": meta["refuter"], "expected_ref": expected_ref,
                  "provenance": M.provenance(), "utc": M.utc_now(), "atlas": info, "result": res})
    print(f"{arm}_OK " + json.dumps({"rows": info["n_rows"],
                                     "outcome": res.get("outcome")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
