"""Greedy rollout with full sequence context.

Feeds the full trajectory history to the model at each step,
matching training-time behavior (causal attention over sequence).

Usage:
  python scripts/sokoban_rollout_v2.py \
    --config configs/SOK_A7_s42.yaml \
    --checkpoint results/SOK_A7/42/checkpoint.pt \
    --levels-dir data/boxoban/levels/unfiltered/valid \
    --max-levels 500 --max-steps 120 --device cuda
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml
import sys
sys.path.insert(0, '.')

from scripts.sokoban_rollout import (
    encode_grid, apply_action, is_solved, parse_level_file, ACTION_NAMES,
)
from src.train import build_model
from src.task import TaskBatch


def greedy_rollout_contextual(model, grid_str, max_steps, device):
    """Rollout with full trajectory context at each step."""
    current_grid = grid_str
    trajectory_inputs = []  # accumulate [504]-dim vectors
    model.eval()

    for step in range(max_steps):
        # Build input for current step
        grid_enc = encode_grid(current_grid)
        prev_action = torch.zeros(4)
        if step > 0:
            prev_action[predicted_action] = 1.0

        inp = torch.zeros(504)
        inp[:500] = grid_enc
        inp[500:] = prev_action
        trajectory_inputs.append(inp)

        # Build full sequence [1, T, 504] where T = step+1
        T = len(trajectory_inputs)
        x = torch.stack(trajectory_inputs).unsqueeze(0).to(device)  # [1, T, 504]

        # Create dummy batch for model forward
        y = torch.zeros(1, T, 4, device=device)
        mask = torch.zeros(1, T, device=device)
        mask[0, -1] = 1.0  # only care about last position
        batch = TaskBatch(inputs=x, targets=y, mask=mask, length=T)

        with torch.no_grad():
            _, metrics = model(batch)
            # Get logits at last position
            enc = model.input_enc(x)
            if model.stats_matcher is not None:
                enc = model.stats_matcher(enc)
            h = model.backbone(enc).float()

            if model.use_ntm:
                # NTM stepwise
                ntm_state = model.ntm.init_state(1, device)
                for t in range(T):
                    r, ntm_state = model.ntm.step(h[:, t], ntm_state)
                logits = model.decoder(torch.cat([h[:, -1], r], dim=-1))
            else:
                logits = model.decoder(h[:, -1])  # last position

        predicted_action = logits.argmax(dim=-1).item()

        # Apply action
        new_grid, moved = apply_action(current_grid, predicted_action)
        current_grid = new_grid

        if is_solved(current_grid):
            return True, step + 1

    return False, max_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--levels-dir", default="data/boxoban/levels/unfiltered/valid")
    ap.add_argument("--train-solutions", default="")
    ap.add_argument("--max-levels", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model = build_model(cfg).to(args.device)
    ckpt = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    current = model.state_dict()
    for k, v in ckpt["trainable"].items():
        current[k] = v
    model.load_state_dict(current)
    model.eval()
    print("Loaded %s (step %s)" % (args.checkpoint, ckpt.get("step", "?")))

    # Load levels
    if args.train_solutions:
        # Use training levels
        solutions = torch.load(args.train_solutions, weights_only=False)
        all_grids = [sol["grid"] for sol in solutions[:args.max_levels]]
        print("Using %d training levels" % len(all_grids))
    else:
        levels_dir = Path(args.levels_dir)
        level_files = sorted(levels_dir.glob("*.txt"))
        all_levels = []
        for lf in level_files:
            all_levels.extend(parse_level_file(str(lf)))
            if len(all_levels) >= args.max_levels:
                break
        all_grids = ['\n'.join(l) for l in all_levels[:args.max_levels]]
        print("Loaded %d levels from %s" % (len(all_grids), args.levels_dir))

    solved = 0
    total = 0
    step_counts = []
    t0 = time.time()

    for i, grid_str in enumerate(all_grids):
        success, steps = greedy_rollout_contextual(
            model, grid_str, args.max_steps, args.device)
        total += 1
        if success:
            solved += 1
            step_counts.append(steps)

        if (i + 1) % 20 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print("  %d/%d: %d/%d solved (%.1f%%) %.2f levels/s" % (
                i+1, len(all_grids), solved, total, solved/total*100, rate))

    elapsed = time.time() - t0
    solve_rate = solved / max(total, 1)
    avg_steps = sum(step_counts) / max(len(step_counts), 1) if step_counts else 0

    print("\n=== RESULTS ===")
    print("Config: %s" % cfg["ablation"])
    print("Levels: %d" % total)
    print("Solved: %d (%.1f%%)" % (solved, solve_rate * 100))
    if step_counts:
        print("Avg steps (solved): %.1f" % avg_steps)
    print("Time: %.0fs" % elapsed)

    result = {
        "config": cfg["ablation"],
        "checkpoint": args.checkpoint,
        "step": ckpt.get("step", 0),
        "levels": total,
        "solved": solved,
        "solve_rate": solve_rate,
        "avg_steps_solved": avg_steps,
        "step_counts": step_counts,
        "version": "v2_contextual",
    }
    out_path = Path(args.checkpoint).parent / "rollout_v2_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print("Saved %s" % out_path)


if __name__ == "__main__":
    main()
