#!/usr/bin/env python3
"""Walk runs/ and emit docs/D4RL_INVENTORY.md — one row per run, with what
artifacts exist vs are missing. Regenerate per commit; never edit the
resulting markdown by hand.

Usage:
    python scripts/aggregate_d4rl_results.py > docs/D4RL_INVENTORY.md
"""
import json
import subprocess
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"


def git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def best_eval(metrics):
    evals = metrics.get("eval", [])
    if not evals:
        return None
    b = max(evals, key=lambda e: e.get("mean_normalized", -1e9))
    return {
        "iter": b["iteration"],
        "norm": b["mean_normalized"],
        "raw": b["mean_return"],
        "eplen": b["mean_length"],
    }


def inspect_run(run_dir: Path) -> dict:
    out = {"tag": run_dir.name, "dir": run_dir}
    meta = run_dir / "meta.json"
    cfg = run_dir / "config.yaml"
    metrics = run_dir / "metrics.json"
    ckpt_dir = run_dir / "checkpoints"
    render_dir = run_dir / "renders"

    out["has_config"] = cfg.exists()
    out["has_meta"] = meta.exists()
    out["has_metrics"] = metrics.exists()

    if meta.exists():
        m = json.loads(meta.read_text())
        out["arch"] = m.get("arch", "?")
        out["env"] = m.get("env", "?")
        out["seed"] = m.get("seed", "?")
        out["iters"] = m.get("iterations_reached", "?")
        out["status"] = m.get("status", "?")
        out["trainable"] = m.get("trainable_params", "?")
        out["git_sha"] = m.get("git_sha", "?")
        out["gpu"] = m.get("gpu", "?")
    else:
        out.update(arch="?", env="?", seed="?", iters="?",
                   status="?", trainable="?", git_sha="?", gpu="?")

    if metrics.exists():
        m = json.loads(metrics.read_text())
        out["n_evals"] = len(m.get("eval", []))
        be = best_eval(m)
        out["best"] = be
        # back-fill fields from config in metrics if meta missing
        if not meta.exists():
            c = m.get("config", {})
            out["arch"] = c.get("ablation", "?").split("_")[0] or "?"
            out["env"] = c.get("env", {}).get("dataset", "?")
            out["seed"] = c.get("seed", "?")
    else:
        out["n_evals"] = 0
        out["best"] = None

    # Checkpoints
    if ckpt_dir.exists():
        iter_ckpts = sorted(ckpt_dir.glob("iter_*.pt"))
        out["n_iter_ckpts"] = len(iter_ckpts)
        out["has_last"] = (ckpt_dir / "last.pt").exists()
        out["has_final"] = (ckpt_dir / "final.pt").exists()
    else:
        out["n_iter_ckpts"] = 0
        out["has_last"] = out["has_final"] = False

    # Renders
    if render_dir.exists():
        iter_renders = sorted(render_dir.glob("iter_*"))
        out["n_render_iters"] = len(iter_renders)
        total_mp4 = sum(1 for _ in render_dir.glob("iter_*/*.mp4"))
        total_npz = sum(1 for _ in render_dir.glob("iter_*/*.npz"))
        out["n_mp4"] = total_mp4
        out["n_npz"] = total_npz
    else:
        out["n_render_iters"] = 0
        out["n_mp4"] = out["n_npz"] = 0

    return out


def render_table(runs):
    """Main inventory table: one row per run."""
    cols = ["Tag", "Arch", "Env", "Seed", "Status", "Iters",
            "Trainable", "Best n-score @iter", "n_evals",
            "metrics.json", "config.yaml", "meta.json",
            "ckpts (last/final/iter)", "renders (iters/mp4/npz)"]
    rows = []
    for r in runs:
        best_str = (
            f"{r['best']['norm']:.1f} @{r['best']['iter']}"
            if r["best"] is not None else "—"
        )
        ckpt_str = (
            f"{'L' if r['has_last'] else '-'}/{'F' if r['has_final'] else '-'}/{r['n_iter_ckpts']}"
        )
        render_str = f"{r['n_render_iters']}/{r['n_mp4']}/{r['n_npz']}"
        rows.append([
            r["tag"], str(r["arch"]), str(r["env"]), str(r["seed"]),
            str(r["status"]), str(r["iters"]),
            f"{r['trainable']:,}" if isinstance(r["trainable"], int) else str(r["trainable"]),
            best_str, str(r["n_evals"]),
            "Y" if r["has_metrics"] else "—",
            "Y" if r["has_config"] else "—",
            "Y" if r["has_meta"] else "—",
            ckpt_str, render_str,
        ])

    # Markdown table
    lines = ["| " + " | ".join(cols) + " |"]
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def missing_analysis(runs):
    out = []
    expected_envs = ["walker2d-medium-v2", "hopper-medium-v2", "halfcheetah-medium-v2"]
    expected_seeds = [42, 1337]
    expected_archs = ["GemmaDT", "RandomSliceDT", "MatchedDT", "FullTrainDT", "MatchedBC"]

    seen = {(r["arch"], str(r["env"]), str(r["seed"])) for r in runs}
    total = 0
    missing = 0
    for arch in expected_archs:
        for env in expected_envs:
            for seed in expected_seeds:
                total += 1
                if (arch, env, str(seed)) not in seen:
                    missing += 1
                    out.append(f"- **MISSING**: {arch}_{env.split('-')[0]}_s{seed}")

    # Per-run artifact gaps
    for r in runs:
        gaps = []
        if r["status"] == "completed":
            if not r["has_final"]:
                gaps.append("no final.pt")
            if r["n_iter_ckpts"] == 0:
                gaps.append("no per-iter ckpts (pre-migration run)")
            if r["n_render_iters"] == 0:
                gaps.append("no renders")
        elif r["status"] == "running":
            pass
        elif r["status"] == "?":
            gaps.append("no meta.json (legacy run)")
        if gaps:
            out.append(f"- **{r['tag']}**: " + ", ".join(gaps))

    out.insert(0, f"**Coverage: {total - missing}/{total} "
                  f"(arch × env × seed) cells filled.**\n")
    return "\n".join(out)


def main():
    if not RUNS.exists():
        print(f"# D4RL Inventory\n\n_no runs/ directory at {RUNS}_")
        return

    run_dirs = sorted([p for p in RUNS.iterdir() if p.is_dir()])
    runs = [inspect_run(p) for p in run_dirs]

    print("# D4RL Run Inventory\n")
    print(f"_Generated by `scripts/aggregate_d4rl_results.py` at commit `{git_sha()}`._\n")
    print("_Do NOT edit by hand — regenerate: `python scripts/aggregate_d4rl_results.py > docs/D4RL_INVENTORY.md`._\n")
    print("## Columns")
    print("- `ckpts`: `L`(last.pt present) `/` `F`(final.pt) `/` `N` iter ckpts")
    print("- `renders`: `<iters>/<mp4 count>/<npz count>`")
    print("- `Best n-score @iter`: best normalized score and which iter achieved it\n")
    print("## Runs table\n")
    print(render_table(runs))
    print("\n## Coverage & missing\n")
    print(missing_analysis(runs))


if __name__ == "__main__":
    main()
