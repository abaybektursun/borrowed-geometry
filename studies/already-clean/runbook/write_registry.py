"""Write bank/w5/REGISTRY.md (SPEC_D1 §10): every figure and number -> generating script, inputs (sha256), DISCOVERY or CONFIRMATORY.
usage: python3 -I write_registry.py <explain worktree root>   (reads bank/w5/verdict/metrics.json and git HEAD there)"""
import hashlib, json, pathlib, subprocess, sys
E = pathlib.Path(sys.argv[1]); m = json.load(open(E / "bank/w5/verdict/metrics.json"))
sha16 = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]
git = lambda *a: subprocess.run(["git", "-C", str(E), *a], capture_output=True, text=True).stdout.strip()
head, verc, figc = git("rev-parse", "--short", "HEAD"), git("log", "-1", "--format=%h", "--", "infra/pg/neurons_verdict.py"), git("log", "-1", "--format=%h", "--", "infra/pg/neurons_figures.py")
L = ["# D1 registry: figure and number → generating script, inputs, DISCOVERY or CONFIRMATORY (SPEC_D1 §10)", "",
     f"Written from `bank/w5/verdict/metrics.json` (sha256 {sha16(E / 'bank/w5/verdict/metrics.json')}…, unblind {m['created_utc']}). Explain worktree HEAD {head}; "
     f"`neurons_verdict.py` last changed {verc}, `neurons_figures.py` last changed {figc}. Every figure's footer prints the metrics sha256 it was drawn from.", "",
     "## Figures (`infra/pg/neurons_figures.py --unblind bank/w5`; svg, pdf/ via svglib+reportlab, png/ via QuickLook)", "", "| figure | content | numbers from | kind |", "|---|---|---|---|"]
for f, c, n, k in [("F1_audit_classes", "Q1 class fractions per model with Wilson intervals, essay reference line labelled", "q1.<cell>.fractions", "CONFIRMATORY (audit sets, 600 poles per model)"),
                   ("F2_strong_rates", "strong rates for positives, near misses, distant and shuffled texts per model", "q1.<cell>.strong_rates", "CONFIRMATORY"),
                   ("F3_grid_population", "double-negative share, dead share, density over the OLMo grid", "q2.grid_population", "CONFIRMATORY (S, 600 poles)"),
                   ("F4_births", "cluster births over the grid, main and non-main", "q2.births", "CONFIRMATORY"),
                   ("F5_parent_test", "parent-test accuracy on late-born clusters, control, chance, random and hard decoys, p_u with interval", "q2.p_u, q2.hard, judge_gate", "CONFIRMATORY (S); the gate's a_ctrl is DISCOVERY (S_gate)"),
                   ("F6_gallery", "three poles' branching trees over training", "q2.gallery", "CONFIRMATORY (illustrative)")]:
    L.append(f"| `{f}.svg` (pdf/, png/) | {c} | `{n}` | {k} |")
L += ["", "## Numbers (`infra/pg/neurons_verdict.py unblind`, `verdict/grid.md`, RESULTS.md)", "", "| number | metrics field | inputs (sha256, first 16) | kind |", "|---|---|---|---|"]
th, jg, q2, qi = m["theta"], m["judge_gate"], m["q2"], m["q2"]["inputs"]
L.append(f"| θ_s = {th['theta_s']:.4f} | `theta` | discovery scores {th['inputs']['scores']['sha256'][:16]} | DISCOVERY (Q4B discovery set, frozen 2026-10-20) |")
L.append(f"| judge gate a_ctrl = {jg['a_ctrl']:.3f} ({jg['n_poles']} poles) | `judge_gate` | judgments {jg['inputs']['judgments']['sha256'][:16]}, clusters {jg['inputs']['clusters']['sha256'][:16]} | DISCOVERY (S_gate, 40 poles) |")
for cell, q in sorted(m["q1"].items()):
    i = q["inputs"]; L.append(f"| Q1 {cell}: ONE {q['fractions']['ONE']['p']:.3f}, UNK {q['fractions']['UNK']['p']:.3f}, kappa {q['kappa_label']:.3f} | `q1.{cell}` | explanations {i['explanations']['sha256'][:16]}, texts {i['texts']['sha256'][:16]}, scores {i['scores']['sha256'][:16]} | CONFIRMATORY (audit set) |")
L.append(f"| p_u = {q2['p_u']['point']:.3f} [{q2['p_u']['ci95'][0]:.3f}, {q2['p_u']['ci95'][1]:.3f}] | `q2.p_u` | judgments {qi['judgments']['sha256'][:16]}, clusters {qi['clusters']['sha256'][:16]}, 16 grid dirs | CONFIRMATORY (S) |")
L.append(f"| p_u sensitivity (T_7/T_15 left out) = {q2['sensitivity_F2_excl_T7_T15']['p_u']['point']:.3f} | `q2.sensitivity_F2_excl_T7_T15` | same | CONFIRMATORY, labelled sensitivity |")
L.append(f"| b = {q2['birth_order']['b']:.3f}, null 97.5th {q2['birth_order']['null_97_5']:.3f}, p = {q2['birth_order']['p']:.4f} | `q2.birth_order` | clusters, grid | CONFIRMATORY |")
L.append(f"| v = {q2['vestigial']['v']:.3f} | `q2.vestigial` | clusters, grid | CONFIRMATORY |")
L.append(f"| H_MIG = {q2['H_MIG']['count']} poles | `q2.H_MIG` | judgments, clusters | CONFIRMATORY |")
L.append(f"| hard decoy accuracy {q2['hard']['accuracy']:.3f}, control {q2['hard']['ctrl_accuracy']:.3f} | `q2.hard` | judgments | CONFIRMATORY, not measurable |")
L.append(f"| r(c) at birth medians {q2['r_at_birth']['median_late_primary']:.3f} / {q2['r_at_birth']['median_all_born']:.3f} | `q2.r_at_birth` | grid | CONFIRMATORY, exploratory |")
cb = q2["center_birth_curve"]; L.append(f"| center birth curve: median first t {cb['blind_max']['median_first_t']} | `q2.center_birth_curve` | per-step probe scores (16 sha256 in `inputs.scores_sha256`), grid stats | CONFIRMATORY data, exploratory reading |")
g2 = m["G2"]; L.append(f"| G2 = {g2['share']:.3f} ({g2['k_confidence_gt_0.5']} of {g2['n_poles']}) | `G2` | {g2['input']} | DISCOVERY (S_gate at T_0) |")
L.append(f"| Holm: b {m['holm']['b']:.4f}, v {m['holm']['v']:.4f} | `holm` | the two p-values | CONFIRMATORY |")
L += ["", "Kinds: DISCOVERY = set or tuned on the discovery sets or S_gate before any confirmation number was read; CONFIRMATORY = read once at W5 on the audit sets and S. Reproduce with `runbook/w5_run.sh all` (drafts repo; `CENTER=` for the center probe), then `runbook/results_hand_edits.py` and this script."]
(E / "bank/w5/REGISTRY.md").write_text("\n".join(L) + "\n"); print("REGISTRY.md:", len(L), "lines")
