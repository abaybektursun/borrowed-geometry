"""Greedy rollout solve-rate evaluation for trained Sokoban BC policies.

Loads a trained model, runs greedy rollout on held-out levels,
measures solve rate.

Usage:
  python scripts/sokoban_rollout.py \
    --config configs/SOK_A7_s42.yaml \
    --checkpoint results/SOK_A7/42/checkpoint.pt \
    --levels-dir data/boxoban/levels/unfiltered/valid \
    --max-levels 500 \
    --device cuda
"""
import argparse
import json
import time
from pathlib import Path

import torch

# Sokoban grid constants
CELL_CHARS = {'#': 0, ' ': 1, '@': 2, '$': 3, '.': 4, '+': 2, '*': 3}
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left
ACTION_NAMES = ['up', 'right', 'down', 'left']


def parse_level_file(path):
    with open(path) as f:
        lines = f.readlines()
    levels = []
    current = []
    for line in lines:
        line = line.rstrip('\n')
        if line.startswith(';'):
            if current:
                levels.append(current)
            current = []
        elif line:
            current.append(line.ljust(10)[:10])
    if current:
        levels.append(current)
    return levels


def encode_grid(grid_str):
    """Encode 10x10 grid as [500] one-hot vector."""
    lines = grid_str.split('\n')
    cells = []
    for line in lines:
        for ch in line[:10]:
            cells.append(CELL_CHARS.get(ch, 1))
    while len(cells) < 100:
        cells.append(0)
    t = torch.zeros(100, 5)
    for i, c in enumerate(cells):
        t[i, c] = 1.0
    return t.reshape(-1)


def apply_action(grid_str, action):
    """Apply action to grid, return (new_grid_str, moved)."""
    lines = [list(row.ljust(10)[:10]) for row in grid_str.split('\n')]
    targets = set()
    pr, pc = None, None
    for r in range(10):
        for c in range(10):
            if lines[r][c] in ('@', '+'):
                pr, pc = r, c
            if lines[r][c] in ('.', '+', '*'):
                targets.add((r, c))

    if pr is None:
        return grid_str, False

    dr, dc = ACTIONS[action]
    nr, nc = pr + dr, pc + dc

    if nr < 0 or nr >= 10 or nc < 0 or nc >= 10:
        return grid_str, False
    if lines[nr][nc] == '#':
        return grid_str, False

    if lines[nr][nc] in ('$', '*'):
        br, bc = nr + dr, nc + dc
        if br < 0 or br >= 10 or bc < 0 or bc >= 10:
            return grid_str, False
        if lines[br][bc] in ('#', '$', '*'):
            return grid_str, False
        lines[br][bc] = '*' if (br, bc) in targets else '$'
        lines[nr][nc] = '+' if (nr, nc) in targets else '@'
    else:
        lines[nr][nc] = '+' if (nr, nc) in targets else '@'

    lines[pr][pc] = '.' if (pr, pc) in targets else ' '
    return '\n'.join(''.join(row) for row in lines), True


def is_solved(grid_str):
    """Check if all targets have boxes (no '.' remaining without box)."""
    lines = grid_str.split('\n')
    for r, line in enumerate(lines):
        for c, ch in enumerate(line[:10]):
            if ch == '.':  # target without box
                return False
            if ch == '+':  # player on target (no box)
                return False
    return True


def greedy_rollout(model, grid_str, max_steps, device):
    """Run greedy rollout from initial grid. Returns (solved, steps_taken)."""
    current_grid = grid_str
    prev_action = torch.zeros(4)
    model.eval()

    for step in range(max_steps):
        # Encode state
        grid_enc = encode_grid(current_grid)
        x = torch.zeros(1, 1, 504, device=device)
        x[0, 0, :500] = grid_enc.to(device)
        x[0, 0, 500:] = prev_action.to(device)

        # Predict action
        with torch.no_grad():
            enc = model.input_enc(x)
            if model.stats_matcher is not None:
                enc = model.stats_matcher(enc)
            h = model.backbone(enc)
            h = h.float()
            if model.use_ntm:
                # For NTM models, need stepwise processing
                ntm_state = model.ntm.init_state(1, device)
                r, ntm_state = model.ntm.step(h[:, 0], ntm_state)
                logits = model.decoder(torch.cat([h[:, 0], r], dim=-1))
            else:
                logits = model.decoder(h[:, 0])

        action = logits.argmax(dim=-1).item()

        # Apply action
        new_grid, moved = apply_action(current_grid, action)
        current_grid = new_grid

        if is_solved(current_grid):
            return True, step + 1

        prev_action = torch.zeros(4)
        prev_action[action] = 1.0

    return False, max_steps


def main():
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--levels-dir", default="data/boxoban/levels/unfiltered/valid")
    ap.add_argument("--max-levels", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    # Build model
    import sys
    sys.path.insert(0, '.')
    from src.train import build_model

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model = build_model(cfg).to(args.device)

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    current = model.state_dict()
    for k, v in ckpt["trainable"].items():
        current[k] = v
    model.load_state_dict(current)
    model.eval()
    print(f"Loaded {args.checkpoint} (step {ckpt.get('step', '?')})")

    # Load levels
    levels_dir = Path(args.levels_dir)
    level_files = sorted(levels_dir.glob("*.txt"))
    all_levels = []
    for lf in level_files:
        all_levels.extend(parse_level_file(str(lf)))
        if len(all_levels) >= args.max_levels:
            break
    all_levels = all_levels[:args.max_levels]
    print(f"Loaded {len(all_levels)} levels from {args.levels_dir}")

    # Run rollouts
    solved = 0
    total = 0
    step_counts = []
    t0 = time.time()

    for i, grid_lines in enumerate(all_levels):
        grid_str = '\n'.join(grid_lines)
        success, steps = greedy_rollout(model, grid_str, args.max_steps, args.device)
        total += 1
        if success:
            solved += 1
            step_counts.append(steps)

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"  {i+1}/{len(all_levels)}: {solved}/{total} solved "
                  f"({solved/total*100:.1f}%) {rate:.1f} levels/s")

    elapsed = time.time() - t0
    solve_rate = solved / max(total, 1)
    avg_steps = sum(step_counts) / max(len(step_counts), 1)

    print(f"\n=== RESULTS ===")
    print(f"Config: {cfg['ablation']}")
    print(f"Levels: {total}")
    print(f"Solved: {solved} ({solve_rate*100:.1f}%)")
    if step_counts:
        print(f"Avg steps (solved): {avg_steps:.1f}")
        print(f"Max steps (solved): {max(step_counts)}")
    print(f"Time: {elapsed:.0f}s")

    # Save results
    result = {
        "config": cfg["ablation"],
        "checkpoint": args.checkpoint,
        "step": ckpt.get("step", 0),
        "levels": total,
        "solved": solved,
        "solve_rate": solve_rate,
        "avg_steps_solved": avg_steps if step_counts else 0,
        "step_counts": step_counts,
    }
    out_path = Path(args.checkpoint).parent / "rollout_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
