"""Quick test: rollout on training levels vs validation levels.
Diagnoses whether 0% val solve rate is memorization or a bug."""
import torch
import yaml
import sys
sys.path.insert(0, '.')

from scripts.sokoban_rollout import greedy_rollout, parse_level_file
from src.train import build_model

# Load A7 model
with open("configs/SOK_A7_s42.yaml") as f:
    cfg = yaml.safe_load(f)
model = build_model(cfg).to("cuda")
ckpt = torch.load("results/SOK_A7/42/checkpoint.pt", weights_only=False, map_location="cpu")
current = model.state_dict()
for k, v in ckpt["trainable"].items():
    current[k] = v
model.load_state_dict(current)
model.eval()

# Test on TRAINING levels
solutions = torch.load("data/boxoban/solutions_train.pt", weights_only=False)
solved_train = 0
for i in range(50):
    sol = solutions[i]
    grid_str = sol["grid"]
    optimal = sol["num_steps"]
    success, steps = greedy_rollout(model, grid_str, 200, "cuda")
    if success:
        solved_train += 1
    if i < 10:
        print("Train %d: solved=%s steps=%d optimal=%d" % (i, success, steps, optimal))

print("\nTrain levels: %d/50 solved (%.0f%%)" % (solved_train, solved_train/50*100))

# Test on VALIDATION levels
val_levels = parse_level_file("data/boxoban/levels/unfiltered/valid/000.txt")
solved_val = 0
for i in range(50):
    grid_str = '\n'.join(val_levels[i])
    success, steps = greedy_rollout(model, grid_str, 200, "cuda")
    if success:
        solved_val += 1
    if i < 10:
        print("Val %d: solved=%s steps=%d" % (i, success, steps))

print("\nVal levels: %d/50 solved (%.0f%%)" % (solved_val, solved_val/50*100))
