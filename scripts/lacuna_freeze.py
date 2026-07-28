#!/usr/bin/env python3
"""LACUNA freeze record (spec §0 freeze mechanics, §9 step 2) — control-plane only, no models.

Re-verifies the §13 reuse ledger LINE BY LINE against the tree being frozen (a ledger entry whose
file/symbol has moved is a freeze BLOCKER, not a footnote), hashes the spec, records the resolved
model SHAs from the G0 artifact, and writes results/lacuna/freeze.json.

  .pgvenv/bin/python scripts/lacuna_freeze.py --g0 <path to G0 metrics.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC = ROOT / "studies/lineage/paligemma1-pi0/research/2026-07-27_lacuna_program_spec.md"

# (surface, file, symbol-or-regex that must be present) — the §13 ledger, machine-checkable.
LEDGER = [
    ("inherit_pg1.eval_pg1", "infra/pg/inherit_pg1.py", r"^def eval_pg1\("),
    ("battery_tasks.bootstrap_S_ci", "infra/pg/battery_tasks.py", r"^def bootstrap_S_ci\("),
    ("mm battery components", "infra/aws_pg/jobs/_cleave_shared.py", r'MM_COMPONENTS = \("vqav2", "coco_cider"\)'),
    ("make_battery_ctx", "infra/aws_pg/jobs/_stencil_shared.py", r"^def make_battery_ctx\("),
    ("CIDEr-D via pycocoevalcap", "infra/pg/battery_tasks.py", r"pycocoevalcap"),
    ("TextVQA scorer", "infra/pg/battery_tasks.py", r"^def _textvqa_score\("),
    ("RefCOCO-loc scorer", "infra/pg/battery_tasks.py", r"^def _refcoco_score\("),
    ("RefCOCO loc decode", "infra/pg/battery_tasks.py", r"^def _decode_loc_box\("),
    ("own-embed extraction", "infra/aws_pg/jobs/ownembed_extract_gate.py", r"^def load_embed_head\("),
    ("own-embed retention", "infra/aws_pg/jobs/ownembed_retention.py", r"^def "),
    ("cloze/MCQ policy shell", "infra/aws_pg/jobs/policy_content_readout.py", r"^def _build_ownembed_model\("),
    ("matched-random-ΔW null", "infra/aws_pg/jobs/policy_content_readout.py", r"^def matched_dw_decoder\("),
    ("RFP reading task", "infra/aws_pg/jobs/read_from_passage_control.py", r"^def reader_verdict\("),
    ("RFP item builder", "infra/pg/read_from_passage.py", r"^def build_synth\("),
    ("w12 analytic matched-rotation null", "infra/pg/w8_weight_activation.py",
     r"^def empirical_random_subspace_overlap\("),
    ("w12 subspace overlap", "infra/pg/w8_weight_activation.py", r"^def subspace_overlap\("),
    ("invcore activation capture", "infra/aws_pg/jobs/invariant_core_func.py", r"^class _InputCapture:"),
    ("invcore blank-image ppl", "infra/aws_pg/jobs/invariant_core_func.py", r"^def _ppl_blankimg\("),
    ("invcore text-block locator", "infra/aws_pg/jobs/invariant_core_func.py", r"^def _locate_text_block\("),
    ("ctrliface_lerobot bindings", "infra/pg/ctrliface_lerobot.py", r"^def build_loader\("),
    ("lerobot-eval harness (N5a)", "infra/aws_pg/jobs/n5a_pi0_libero_eval.py", r"^def _install\("),
    ("random decoder floor", "infra/aws_pg/jobs/vlat_retention.py", r"^def _random_decoder_sd\("),
    ("PG1 decoder extraction", "infra/aws_pg/jobs/vlat_retention.py", r"^def _extract_decoder\("),
    ("swap-back text shell", "infra/pg/vlat_swapback.py", r"^def load_swapback_model\("),
    ("pi0 backbone remap", "infra/pg/pi0_port.py", r"^def remap_backbone_lm\("),
    ("mm task builder", "infra/pg/projector_ablation.py", r"^def build_tasks\("),
    ("streaming item loader", "infra/pg/projector_ablation.py", r"^def load_eval_items\("),
    ("content hash key", "infra/pg/projector_ablation.py", r"^def _content_hash\("),
    ("hash parity split", "infra/pg/w16_probes.py", r"^def is_discovery\("),
    ("compute_baselines", "scripts/compute_baselines.py", r"^def best_checkpoint\("),
    # NEW surfaces this program adds (must EXIST at freeze, and are named as NEW in §13)
    ("NEW lacuna_core", "infra/pg/lacuna_core.py", r"^def label_row\("),
    ("NEW lacuna_shell re-shell", "infra/pg/lacuna_shell.py", r"^def build_row_policy\("),
    ("NEW STITCH-0 builder", "infra/pg/lacuna_shell.py", r"^def build_row_stitch0\("),
    ("NEW gray paired forward", "infra/pg/lacuna_shell.py", r"^def gray_task\("),
    ("NEW question-only scorer", "infra/pg/lacuna_shell.py", r"^def textonly_scores\("),
    ("NEW U3/U4 constructors", "infra/pg/lacuna_units.py", r"^def build_unit\("),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g0", default="", help="path to the G0 metrics.json (for the resolved SHAs)")
    ap.add_argument("--out", default="results/lacuna")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    rows, bad = [], []
    for surface, rel, pat in LEDGER:
        p = ROOT / rel
        ok, line = False, None
        if p.exists():
            rx = re.compile(pat, re.M)
            for i, ln in enumerate(p.read_text().splitlines(), 1):
                if rx.search(ln):
                    ok, line = True, i
                    break
        rows.append({"surface": surface, "file": rel, "pattern": pat, "verified": ok, "line": line})
        if not ok:
            bad.append(surface)
    if bad:
        raise SystemExit(f"FREEZE BLOCKED — {len(bad)} ledger entries unverified: {bad}")

    spec = SPEC.read_bytes()
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                           capture_output=True, text=True, check=True).stdout.strip()
    rec = {"object": "lacuna_freeze_v1",
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "branch": "science/lacuna", "commit": head,
           "worktree_dirty": bool(dirty), "dirty_files": dirty.splitlines(),
           "spec_path": str(SPEC.relative_to(ROOT)),
           "spec_sha256": hashlib.sha256(spec).hexdigest(),
           "spec_bytes": len(spec),
           "ledger_verified": rows, "n_ledger": len(rows)}
    if a.g0:
        g0 = json.loads(pathlib.Path(a.g0).read_text())
        rec["g0_green"] = g0.get("green")
        rec["resolved_shas"] = g0.get("sections", {}).get("E", {}).get("repo_shas")
        rec["g0_theta_null_demo"] = g0["sections"]["A"]["theta_null"]["theta_null"]
        assert rec["g0_green"], "FREEZE BLOCKED — G0 is not green"
    (out / "freeze.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "ledger_verified"}, indent=2))
    print(f"\nledger: {len(rows)}/{len(rows)} verified → {out/'freeze.json'}")


if __name__ == "__main__":
    main()
