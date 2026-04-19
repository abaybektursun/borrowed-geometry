"""Debug: check if model predicts correct first actions on training levels."""
import torch
import yaml
import sys
sys.path.insert(0, '.')

from scripts.sokoban_rollout import encode_grid, apply_action, is_solved, ACTION_NAMES
from src.train import build_model

with open("configs/SOK_A7_s42.yaml") as f:
    cfg = yaml.safe_load(f)
model = build_model(cfg).to("cuda")
ckpt = torch.load("results/SOK_A7/42/checkpoint.pt", weights_only=False, map_location="cpu")
current = model.state_dict()
for k, v in ckpt["trainable"].items():
    current[k] = v
model.load_state_dict(current)
model.eval()

solutions = torch.load("data/boxoban/solutions_train.pt", weights_only=False)

correct_first = 0
correct_total = 0
total_actions = 0

for i in range(20):
    sol = solutions[i]
    grid_str = sol["grid"]
    actions = sol["solution"]

    current_grid = grid_str
    prev_action = torch.zeros(4)
    n_correct = 0

    for t in range(min(len(actions), 10)):
        grid_enc = encode_grid(current_grid)
        x = torch.zeros(1, 1, 504, device="cuda")
        x[0, 0, :500] = grid_enc.to("cuda")
        x[0, 0, 500:] = prev_action.to("cuda")

        with torch.no_grad():
            enc = model.input_enc(x)
            if model.stats_matcher is not None:
                enc = model.stats_matcher(enc)
            h = model.backbone(enc).float()
            logits = model.decoder(h[:, 0])

        pred = logits.argmax(dim=-1).item()
        true_action = actions[t]

        if t == 0:
            if pred == true_action:
                correct_first += 1

        if pred == true_action:
            n_correct += 1
            correct_total += 1
        total_actions += 1

        # Apply TRUE action (not predicted) to stay on optimal trajectory
        current_grid, _ = apply_action(current_grid, true_action)
        prev_action = torch.zeros(4)
        prev_action[true_action] = 1.0

    print("Level %d: %d/%d correct (first=%s pred=%s true=%s)" % (
        i, n_correct, min(len(actions), 10),
        pred == actions[0],
        ACTION_NAMES[logits[0].argmax().item()] if t == 0 else "...",
        ACTION_NAMES[actions[0]]))

print("\nFirst action correct: %d/20 (%.0f%%)" % (correct_first, correct_first/20*100))
print("Overall accuracy (on optimal traj): %d/%d (%.1f%%)" % (
    correct_total, total_actions, correct_total/total_actions*100))
