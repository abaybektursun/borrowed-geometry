"""BFS solver for Boxoban levels. Finds optimal (shortest) solutions.

Usage:
  python scripts/solve_boxoban.py \
    --levels-dir data/boxoban/levels/unfiltered/train \
    --out data/boxoban/solutions_train.pt \
    --max-levels 5000 \
    --max-states 500000

Saves list of dicts: {grid: str, solution: list[int], num_steps: int}
Actions: 0=up, 1=right, 2=down, 3=left
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import torch

# Cell encoding
WALL = 0
FLOOR = 1
PLAYER = 2
BOX = 3
TARGET = 4

CHAR_TO_CELL = {
    '#': WALL,
    ' ': FLOOR,
    '@': PLAYER,
    '$': BOX,
    '.': TARGET,
    '+': PLAYER,  # player on target
    '*': BOX,     # box on target
}

# Actions: (dr, dc)
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left


def parse_level_file(path: str) -> list[list[str]]:
    """Parse a Boxoban level file. Returns list of 10-line grids."""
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


def parse_grid(lines: list[str]):
    """Parse grid lines into (walls, targets, initial_boxes, player_pos)."""
    walls = set()
    targets = set()
    boxes = set()
    player = None

    for r, line in enumerate(lines):
        for c, ch in enumerate(line):
            if ch == '#':
                walls.add((r, c))
            elif ch == '@':
                player = (r, c)
            elif ch == '$':
                boxes.add((r, c))
            elif ch == '.':
                targets.add((r, c))
            elif ch == '+':  # player on target
                player = (r, c)
                targets.add((r, c))
            elif ch == '*':  # box on target
                boxes.add((r, c))
                targets.add((r, c))

    return walls, targets, frozenset(boxes), player


def is_corner_deadlock(pos, walls):
    """Check if a position is a corner (box can never be pushed out)."""
    r, c = pos
    # Check all 4 corner configurations
    wall_up = (r - 1, c) in walls
    wall_down = (r + 1, c) in walls
    wall_left = (r, c - 1) in walls
    wall_right = (r, c + 1) in walls
    return (wall_up or wall_down) and (wall_left or wall_right)


def solve_bfs(walls, targets, initial_boxes, player, max_states=500000):
    """BFS solver. Returns action list or None if unsolvable within budget."""
    # Precompute corner deadlock positions (non-target corners)
    deadlock_corners = set()
    for r in range(10):
        for c in range(10):
            if (r, c) not in walls and (r, c) not in targets:
                if is_corner_deadlock((r, c), walls):
                    deadlock_corners.add((r, c))

    start_state = (player, initial_boxes)
    if initial_boxes == targets:
        return []

    queue = deque([(start_state, [])])
    visited = {start_state}
    states_explored = 0

    while queue and states_explored < max_states:
        (pr, pc), boxes = queue.popleft()
        states_explored += 1

        for action, (dr, dc) in enumerate(ACTIONS):
            nr, nc = pr + dr, pc + dc

            # Can't move into wall
            if (nr, nc) in walls:
                continue

            new_boxes = boxes
            if (nr, nc) in boxes:
                # Pushing a box
                br, bc = nr + dr, nc + dc
                if (br, bc) in walls or (br, bc) in boxes:
                    continue  # can't push
                # Check corner deadlock
                if (br, bc) in deadlock_corners:
                    continue
                new_boxes = frozenset((boxes - {(nr, nc)}) | {(br, bc)})

            new_state = ((nr, nc), new_boxes)
            if new_state in visited:
                continue
            visited.add(new_state)

            new_actions = action  # store just the action, reconstruct path from parent
            path = queue_actions = actions + [action]  # full path

            if new_boxes == targets:
                return path

            queue.append((new_state, path))

    return None  # unsolvable within budget


def solve_bfs_compact(walls, targets, initial_boxes, player, max_states=500000):
    """Memory-efficient BFS. Stores parent pointers instead of full paths."""
    deadlock_corners = set()
    for r in range(10):
        for c in range(10):
            if (r, c) not in walls and (r, c) not in targets:
                if is_corner_deadlock((r, c), walls):
                    deadlock_corners.add((r, c))

    start_state = (player, initial_boxes)
    if initial_boxes == targets:
        return []

    # parent[state] = (prev_state, action)
    parent = {start_state: None}
    queue = deque([start_state])
    states_explored = 0

    while queue and states_explored < max_states:
        state = queue.popleft()
        (pr, pc), boxes = state
        states_explored += 1

        for action, (dr, dc) in enumerate(ACTIONS):
            nr, nc = pr + dr, pc + dc

            if (nr, nc) in walls:
                continue

            new_boxes = boxes
            if (nr, nc) in boxes:
                br, bc = nr + dr, nc + dc
                if (br, bc) in walls or (br, bc) in boxes:
                    continue
                if (br, bc) in deadlock_corners:
                    continue
                new_boxes = frozenset((boxes - {(nr, nc)}) | {(br, bc)})

            new_state = ((nr, nc), new_boxes)
            if new_state in parent:
                continue
            parent[new_state] = (state, action)

            if new_boxes == targets:
                # Reconstruct path
                path = []
                s = new_state
                while parent[s] is not None:
                    prev, act = parent[s]
                    path.append(act)
                    s = prev
                path.reverse()
                return path

            queue.append(new_state)

    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-levels", type=int, default=5000)
    ap.add_argument("--max-states", type=int, default=500000)
    args = ap.parse_args()

    levels_dir = Path(args.levels_dir)
    level_files = sorted(levels_dir.glob("*.txt"))

    all_solutions = []
    total = 0
    solved = 0
    failed = 0
    t0 = time.time()

    for lf in level_files:
        levels = parse_level_file(str(lf))
        for grid_lines in levels:
            if total >= args.max_levels:
                break
            total += 1

            walls, targets, boxes, player = parse_grid(grid_lines)
            if player is None:
                failed += 1
                continue

            sol = solve_bfs_compact(walls, targets, boxes, player,
                                    max_states=args.max_states)
            if sol is not None:
                solved += 1
                grid_str = '\n'.join(grid_lines)
                all_solutions.append({
                    'grid': grid_str,
                    'solution': sol,
                    'num_steps': len(sol),
                })
                if solved % 100 == 0:
                    elapsed = time.time() - t0
                    print(f"  {solved}/{total} solved "
                          f"({elapsed:.0f}s, avg {len(sol):.0f} steps)")
            else:
                failed += 1

        if total >= args.max_levels:
            break

    elapsed = time.time() - t0
    print(f"\nDone: {solved}/{total} solved, {failed} failed/skipped "
          f"({elapsed:.0f}s)")
    if all_solutions:
        lens = [s['num_steps'] for s in all_solutions]
        print(f"Solution lengths: min={min(lens)}, max={max(lens)}, "
              f"mean={sum(lens)/len(lens):.1f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(all_solutions, str(out))
    print(f"Saved {len(all_solutions)} solutions to {out}")


if __name__ == "__main__":
    main()
