"""Automated end-to-end parity tests for the V5.2 manuscript, plotting script, figures, and JSON artifacts.

Pure-CPU, fast (< 3s) suite enforcing mechanical parity across:
  - studies/clean_neuron_evolution/V5_LAWS_OF_NEURON_EVOLUTION.md (all tables 1A-3E + Section 5.2)
  - studies/clean_neuron_evolution/v5_physics/plot_v5_laws.py (save_fig stems, layout, sources)
  - studies/clean_neuron_evolution/figures/ (active PNG/PDF outputs, zero obsolete V5 stems)
  - studies/clean_neuron_evolution/results/v5_2/ (all 9 V5.2 artifacts + provenance manifest)
  - studies/clean_neuron_evolution/results/{v4,v5,v5_1}/ (archived anchors & registered gates)
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
MS_PATH = ROOT / "V5_LAWS_OF_NEURON_EVOLUTION.md"
PLOT_PATH = ROOT / "v5_physics" / "plot_v5_laws.py"
FIG_DIR = ROOT / "figures"

OBSOLETE_V5_STEMS = (
    "v5_fig1_inception_clean_to_crowded",
    "v5_fig2_arch_scale_moe_phase_diagram",
    "v5_fig3_posttraining_frozen_skeleton_plastic_bulk",
    "v5_fig4_rlvr_spectral_and_zone_dissection",
)

BANNED_OVERCLAIMS = (
    "Unbreakable",
    "Universal Inverted-U",
    "Lexical-First Proof",
    "exact factorization",
    "near-Gaussian",
    "super-redundant",
    "gate ties down",
    "formally equivalent",
    "to three significant figures",
    "11/12 matrices remain delocalized",
    "RL localizes to high-Fisher neurons",
    "sign flip across all 4 estimators",
    "domain-invariant",
)


# ---------------------------------------------------------------------------
# Cached I/O and strict markdown table parsing helpers
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def load_json(rel_path: str, strict_finite: bool = False) -> dict[str, Any]:
    raw = (ROOT / rel_path).read_text(encoding="utf-8")
    if strict_finite:
        def _reject_constant(val: str) -> Any:
            raise ValueError(f"Non-finite JSON constant {val!r} in {rel_path}")
        return json.loads(raw, parse_constant=_reject_constant)
    return json.loads(raw)


def _assert_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def extract_markdown_table(text: str, header_needle: str) -> list[list[str]]:
    """Locate a unique GFM table by header substring, validate column counts, and return stripped rows."""
    lines = text.splitlines()
    matches: list[list[list[str]]] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-:| ]+\|$", lines[i + 1].strip()):
            header = lines[i]
            hdr_cols = len(header.strip().strip("|").split("|"))
            sep_cols = len(lines[i + 1].strip().strip("|").split("|"))
            assert hdr_cols == sep_cols, (
                f"Malformed GFM table header at line {i + 1}: hdr_cols={hdr_cols} != sep_cols={sep_cols}: {header!r}"
            )
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].startswith("|"):
                parts = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                assert len(parts) == sep_cols, (
                    f"Malformed GFM table row at line {i + 1}: row_cols={len(parts)} != sep_cols={sep_cols}: {lines[i]!r}"
                )
                rows.append(parts)
                i += 1
            if header_needle in header:
                matches.append(rows)
        else:
            i += 1
    assert len(matches) == 1, f"Expected 1 table matching {header_needle!r}, found {len(matches)}"
    return matches[0]


def test_all_markdown_tables_valid_gfm() -> None:
    """Every GFM table in the manuscript must have matching header, separator, and row column counts."""
    lines = read_text(MS_PATH).splitlines()
    n_tables = 0
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-:| ]+\|$", lines[i + 1].strip()):
            n_tables += 1
            hdr_cols = len(lines[i].strip().strip("|").split("|"))
            sep_cols = len(lines[i + 1].strip().strip("|").split("|"))
            assert hdr_cols == sep_cols, f"Table #{n_tables} line {i + 1}: header {hdr_cols} != sep {sep_cols}"
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                row_cols = len(lines[j].strip().strip("|").split("|"))
                assert row_cols == sep_cols, f"Table #{n_tables} line {j + 1}: row {row_cols} != sep {sep_cols}: {lines[j]!r}"
                j += 1
            i = j
        else:
            i += 1
    assert n_tables >= 12, f"Expected >= 12 GFM tables in manuscript, found {n_tables}"


def clean_md(cell: str) -> str:
    s = cell.replace("**", "").replace("`", "")
    s = re.sub(r"[*†‡]+", "", s)
    return s.strip()


def parse_num(token: str) -> float:
    s = clean_md(token).replace(",", "").strip()
    s = re.sub(r"[×%°]$", "", s).strip()
    return float(s)


def parse_slash_nums(cell: str, expected_n: int = 2) -> tuple[float, ...]:
    parts = [p.strip() for p in clean_md(cell).split("/")]
    assert len(parts) == expected_n, f"Expected {expected_n} slash-separated numbers in {cell!r}, got {parts}"
    return tuple(parse_num(p) for p in parts)


def parse_val_and_ci(cell: str) -> tuple[float, float, float]:
    s = clean_md(cell)
    m = re.match(
        r"^([+-]?[\d,]+(?:\.\d+)?)[×%]?\s*\[\s*([+-]?[\d,]+(?:\.\d+)?)\s*,\s*([+-]?[\d,]+(?:\.\d+)?)\s*\]$",
        s,
    )
    assert m is not None, f"Could not parse 'val [lo, hi]' from {cell!r}"
    return tuple(float(g.replace(",", "")) for g in m.groups())  # type: ignore[return-value]


def assert_close(ms_val: float, json_val: float, tol: float, label: str) -> None:
    diff = abs(ms_val - json_val)
    assert diff <= tol, (
        f"Parity mismatch for {label}: manuscript={ms_val} vs json={json_val} "
        f"(|diff|={diff:.6g} > tol={tol})"
    )


def _get_e3_arm_rms(arm_dict: dict[str, Any]) -> float:
    if "perturbation_stats" in arm_dict:
        return float(arm_dict["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"])
    if "perturbation_summary_across_seeds" in arm_dict:
        return float(arm_dict["perturbation_summary_across_seeds"]["macro_mean_post_rmsnorm_write_rms_mean"])
    raise KeyError(f"Missing post-RMSNorm write RMS key in E3 arm: {list(arm_dict.keys())}")


# ---------------------------------------------------------------------------
# Test 1: Figure links, relative paths, save_fig stems, and zero obsolete files
# ---------------------------------------------------------------------------
def test_figure_links_exist_relative_and_no_obsolete_stems() -> None:
    ms_text = read_text(MS_PATH)
    plot_text = read_text(PLOT_PATH)

    # Zero absolute file:/// links anywhere in manuscript
    assert "file:///" not in ms_text, "Manuscript must not contain absolute file:/// links"

    # Extract all markdown links [label](target)
    links = re.findall(r"\[[^\]]*\]\(([^)]+)\)", ms_text)
    assert len(links) >= 6, f"Expected figure links in manuscript, found only {links}"
    for target in links:
        assert not target.startswith(("file://", "/")), f"Non-relative link in manuscript: {target!r}"

    fig_links = [t for t in links if t.startswith("figures/")]
    assert len(fig_links) >= 6, f"Expected >= 6 relative figures/ links, got {fig_links}"
    for rel in fig_links:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Linked figure missing or empty: {p}"

    # Parse save_fig(fig, "<stem>") stems via AST and cross-check with regex
    tree = ast.parse(plot_text)
    ast_stems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "save_fig":
            assert len(node.args) == 2, f"Unexpected save_fig arity: {ast.dump(node)}"
            stem_node = node.args[1]
            assert isinstance(stem_node, ast.Constant) and isinstance(stem_node.value, str)
            ast_stems.append(stem_node.value)

    regex_stems = re.findall(r'save_fig\(\s*fig\s*,\s*["\']([^"\']+)["\']\s*\)', plot_text)
    assert ast_stems == regex_stems, f"AST stems {ast_stems} != regex stems {regex_stems}"
    assert len(ast_stems) == 4, f"Expected 4 save_fig stems in plot_v5_laws.py, got {ast_stems}"
    stem_set = set(ast_stems)

    # Every v5_fig* link in MS matches a current save_fig stem, and every save_fig stem is linked in MS
    ms_v5_stems = {Path(t).stem for t in fig_links if Path(t).stem.startswith("v5_fig")}
    assert ms_v5_stems == stem_set, (
        f"Manuscript v5_fig stems {sorted(ms_v5_stems)} != plot_v5_laws.py stems {sorted(stem_set)}"
    )

    # Both .png and .pdf exist on disk for every save_fig stem
    for stem in ast_stems:
        for ext in (".png", ".pdf"):
            p = FIG_DIR / f"{stem}{ext}"
            assert p.exists() and p.stat().st_size > 0, f"Missing or empty figure output: {p}"

    # Zero obsolete 09:48 V5 stems in figures/ or in MS / plot script
    existing_fig_names = {p.stem for p in FIG_DIR.iterdir() if p.is_file()}
    for obsolete in OBSOLETE_V5_STEMS:
        assert obsolete not in existing_fig_names, f"Obsolete V5 figure still on disk: {obsolete}"
        assert obsolete not in ms_text, f"Obsolete V5 figure stem referenced in manuscript: {obsolete}"
        assert obsolete not in plot_text, f"Obsolete V5 figure stem referenced in plot_v5_laws.py: {obsolete}"


# ---------------------------------------------------------------------------
# Test 2: Banned overclaims & row-major (A, B, C, D) subplot layout
# ---------------------------------------------------------------------------
def test_no_banned_overclaims_and_row_major_plot_layout() -> None:
    ms_text = read_text(MS_PATH)
    plot_text = read_text(PLOT_PATH)

    for phrase in BANNED_OVERCLAIMS:
        pat = re.compile(re.escape(phrase), re.IGNORECASE)
        assert not pat.search(ms_text), f"Banned overclaim {phrase!r} found in manuscript"
        assert not pat.search(plot_text), f"Banned overclaim {phrase!r} found in plot_v5_laws.py"

    # AST verification of strict row-major (A, B, C, D) GridSpec placement in make_fig{1,2,3,4}
    tree = ast.parse(plot_text)
    funcs = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in {"make_fig1", "make_fig2", "make_fig3", "make_fig4"}
    }
    assert set(funcs.keys()) == {"make_fig1", "make_fig2", "make_fig3", "make_fig4"}

    def _extract_gs_rc(node: ast.AST) -> tuple[int, int] | None:
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "gs"
            and isinstance(node.slice, ast.Tuple)
            and len(node.slice.elts) == 2
            and all(isinstance(e, ast.Constant) and isinstance(e.value, int) for e in node.slice.elts)
        ):
            return (int(node.slice.elts[0].value), int(node.slice.elts[1].value))  # type: ignore[union-attr]
        return None

    for fname, fnode in sorted(funcs.items()):
        placements: dict[str, tuple[int, int]] = {}
        titles: dict[str, str] = {}
        for stmt in ast.walk(fnode):
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                var = stmt.targets[0].id
                if isinstance(stmt.value, ast.Call):
                    # Case 1: ax_x = fig.add_subplot(gs[r, c])
                    if (
                        isinstance(stmt.value.func, ast.Attribute)
                        and stmt.value.func.attr == "add_subplot"
                        and len(stmt.value.args) == 1
                    ):
                        rc = _extract_gs_rc(stmt.value.args[0])
                        if rc is not None:
                            placements[var] = rc
                    # Case 2: gs_a = gridspec.GridSpecFromSubplotSpec(..., subplot_spec=gs[0, 0], ...)
                    if (
                        isinstance(stmt.value.func, ast.Attribute)
                        and stmt.value.func.attr == "GridSpecFromSubplotSpec"
                    ):
                        for kw in stmt.value.keywords:
                            if kw.arg == "subplot_spec":
                                rc = _extract_gs_rc(kw.value)
                                if rc is not None:
                                    placements[var] = rc
            if (
                isinstance(stmt, ast.Call)
                and isinstance(stmt.func, ast.Attribute)
                and stmt.func.attr == "set_title"
                and isinstance(stmt.func.value, ast.Name)
                and stmt.args
                and isinstance(stmt.args[0], ast.Constant)
                and isinstance(stmt.args[0].value, str)
            ):
                titles[stmt.func.value.id] = stmt.args[0].value

        a_key = "gs_a" if "gs_a" in placements else "ax_a"
        a_title_key = "ax_a1" if "ax_a1" in titles else "ax_a"
        assert placements.get(a_key) == (0, 0), f"{fname}: panel A not at gs[0, 0] ({placements})"
        assert placements.get("ax_b") == (0, 1), f"{fname}: panel B not at gs[0, 1] ({placements})"
        assert placements.get("ax_c") == (1, 0), f"{fname}: panel C not at gs[1, 0] ({placements})"
        assert placements.get("ax_d") == (1, 1), f"{fname}: panel D not at gs[1, 1] ({placements})"

        assert titles.get(a_title_key, "").startswith("A."), f"{fname}: A title mismatch: {titles}"
        assert titles.get("ax_b", "").startswith("B."), f"{fname}: B title mismatch: {titles}"
        assert titles.get("ax_c", "").startswith("C."), f"{fname}: C title mismatch: {titles}"
        assert titles.get("ax_d", "").startswith("D."), f"{fname}: D title mismatch: {titles}"


# ---------------------------------------------------------------------------
# Test 3: E1 Law 1 Table 1A (17 ckpts), Kill-Switch Table 1B (5 steps), and P4
# ---------------------------------------------------------------------------
def test_e1_law1_table1a_and_killswitch_table1b_parity() -> None:
    ms_text = read_text(MS_PATH)
    e1 = load_json("results/v5_2/v5_2_e1_law1_hardened.json", strict_finite=True)
    ks = load_json("results/v5/p1/p1_attn_frozen_killswitch.json")
    p4 = load_json("results/v5/p4/p4_synthetic_4layer.json")

    # --- Table 1A (all 17 checkpoints across 4 model families) ---
    rows_1a = extract_markdown_table(ms_text, "Model (Layers) & Checkpoint (Commit SHA Prefix)")
    model_map = {
        "OLMo-3-7B": "olmo3-7b",
        "OLMo-2-1B": "olmo2-1b",
        "Pythia-6.9B": "pythia-6.9b",
        "Pythia-160M": "pythia-160m",
    }

    current_model: str | None = None
    seen_ckpts: list[tuple[str, str]] = []
    for row in rows_1a:
        first = clean_md(row[0])
        if all(c == "" for c in row[1:]):
            matched = [v for k, v in model_map.items() if k in first]
            assert len(matched) == 1, f"Unrecognized Table 1A model header row: {row}"
            current_model = matched[0]
            continue

        assert current_model is not None
        m = re.match(r"^([^\s(]+)\s*\(([0-9a-f]{12})\)$", first)
        assert m is not None, f"Could not parse checkpoint & SHA in Table 1A cell: {row[0]!r}"
        ckpt, sha12 = m.group(1), m.group(2)
        seen_ckpts.append((current_model, ckpt))

        md = e1["models"][current_model]
        by_ckpt = md["by_checkpoint"][ckpt]
        assert by_ckpt["resolved_commit_sha"].startswith(sha12), (
            f"SHA prefix mismatch for {current_model}/{ckpt}: MS {sha12} vs JSON {by_ckpt['resolved_commit_sha']}"
        )
        curve_by_ckpt = {entry["ckpt"]: entry for entry in md["inverted_u_curve"]}
        cur = curve_by_ckpt[ckpt]

        # Integrity gates on E1
        assert cur["gates"]["max_abs_frac_diff"] == 0.0
        assert cur["gates"]["frac_diff_gate_pass"] is True
        assert cur["gates"]["identity_kl_gate_pass"] is True

        z_mol, z_rom = parse_slash_nums(row[1])
        ez_mol, ez_rom = parse_slash_nums(row[2])
        c_mol, c_rom = parse_slash_nums(row[3])
        ec_mol, ec_rom = parse_slash_nums(row[4])
        f1_z, f1_c = parse_slash_nums(row[5])

        prefix = f"Table1A {current_model}/{ckpt}"
        assert_close(z_mol, cur["mean_rot_over_nat_zero"]["mean"], 0.00055, f"{prefix} zero MoL")
        assert_close(z_rom, cur["ratio_of_means_zero"]["mean"], 0.00055, f"{prefix} zero RoM")
        assert_close(ez_mol, cur["mean_rot_over_nat_energy_matched_zero"]["mean"], 0.00055, f"{prefix} EM-zero MoL")
        assert_close(ez_rom, cur["ratio_of_means_energy_matched_zero"]["mean"], 0.00055, f"{prefix} EM-zero RoM")
        assert_close(c_mol, cur["mean_rot_over_nat_cond_mean"]["mean"], 0.00055, f"{prefix} cond MoL")
        assert_close(c_rom, cur["ratio_of_means_cond_mean"]["mean"], 0.00055, f"{prefix} cond RoM")
        assert_close(ec_mol, cur["mean_rot_over_nat_energy_matched_cond_mean"]["mean"], 0.00055, f"{prefix} EM-cond MoL")
        assert_close(ec_rom, cur["ratio_of_means_energy_matched_cond_mean"]["mean"], 0.00055, f"{prefix} EM-cond RoM")
        assert_close(f1_z, cur["F1_global_removed_energy_zero"]["mean"], 0.00055, f"{prefix} F1_rem zero")
        assert_close(f1_c, cur["F1_global_removed_energy_cond"]["mean"], 0.00055, f"{prefix} F1_rem cond")

    assert len(seen_ckpts) == 17, f"Expected 17 Table 1A checkpoints, parsed {len(seen_ckpts)}"
    expected_total = sum(len(md["by_checkpoint"]) for md in e1["models"].values())
    assert len(seen_ckpts) == expected_total

    # --- Table 1B (5 steps of Attention-Frozen Kill-Switch) ---
    rows_1b = extract_markdown_table(ms_text, "`arm1_full` Val Loss")
    t_full = {int(pt["step"]): pt for pt in ks["arms"]["arm1_full"]["trajectory"]}
    t_frz = {int(pt["step"]): pt for pt in ks["arms"]["arm2_attn_frozen"]["trajectory"]}
    assert len(rows_1b) == 5

    for row in rows_1b:
        step = int(parse_num(row[0]))
        pf = t_full[step]
        pz = t_frz[step]
        assert_close(parse_num(row[1]), pf["val_loss"], 0.0015, f"Table1B step{step} arm1 val_loss")
        assert_close(parse_num(row[2]), pf["induction"]["max_head_score"], 0.0015, f"Table1B step{step} arm1 ind")
        assert_close(parse_num(row[3]), pf["ablation_922"]["mean_ablation"]["rot_over_nat_kl"], 0.0015, f"Table1B step{step} arm1 mean kl")
        assert_close(parse_num(row[4]), pz["val_loss"], 0.0015, f"Table1B step{step} arm2 val_loss")
        assert_close(parse_num(row[5]), pz["induction"]["max_head_score"], 0.0015, f"Table1B step{step} arm2 ind")
        assert_close(parse_num(row[6]), pz["ablation_922"]["mean_ablation"]["rot_over_nat_kl"], 0.0015, f"Table1B step{step} arm2 mean kl")
        assert_close(parse_num(row[7]), pz["f1"]["bot_92.2pct"]["F1_learned_ratio"], 0.0015, f"Table1B step{step} arm2 F1_bot92.2")

    # Verify kill-switch level/gain retention and frozen drift == 0.0
    assert ks["arms"]["arm2_attn_frozen"]["max_frozen_drift"] == 0.0
    kl_full_512 = t_full[512]["ablation_922"]["mean_ablation"]["rot_over_nat_kl"]
    kl_frz_512 = t_frz[512]["ablation_922"]["mean_ablation"]["rot_over_nat_kl"]
    kl_step0 = t_full[0]["ablation_922"]["mean_ablation"]["rot_over_nat_kl"]
    assert_close(86.8, 100.0 * kl_frz_512 / kl_full_512, 0.1, "Kill-switch level retention %")
    assert_close(83.5, 100.0 * (kl_frz_512 - kl_step0) / (kl_full_512 - kl_step0), 0.1, "Kill-switch gain retention %")

    # --- P4 synthetic 4-layer convergence cell means & individual seed range ---
    cell_gaps = [float(v["mean_gap_to_h_star"]) for v in p4["cell_summary"].values()]
    indiv_gaps = [
        float(run["final_gap_to_h_star"])
        for cell_runs in p4["runs"].values()
        for run in cell_runs
    ]
    assert len(indiv_gaps) == 9
    assert_close(0.036, min(cell_gaps), 0.001, "P4 min cell mean_gap_to_h_star")
    assert_close(0.046, max(cell_gaps), 0.001, "P4 max cell mean_gap_to_h_star")
    assert_close(0.033, min(indiv_gaps), 0.001, "P4 min individual final_gap_to_h_star")
    assert_close(0.049, max(indiv_gaps), 0.001, "P4 max individual final_gap_to_h_star")
    assert "0.036–0.046" in ms_text and "0.033–0.049" in ms_text


# ---------------------------------------------------------------------------
# Test 4: Law 2 Table 2A (10 models), plot source parity, +88.66%, Haar-Fisher, Gate-0
# ---------------------------------------------------------------------------
def test_law2_table2a_and_haar_fisher_theorem_parity() -> None:
    ms_text = read_text(MS_PATH)
    plot_text = read_text(PLOT_PATH)

    p2_70 = load_json("results/v5/p2/p2_pythia70m.json")
    p2_410 = load_json("results/v5/p2/p2_pythia410m.json")
    p2_1p4 = load_json("results/v5/p2/p2_pythia1.4b.json")
    p2_12 = load_json("results/v5/p2/p2_pythia12b.json")
    p2_o1 = load_json("results/v5/p2/p2_olmo1-7b.json")
    p2_moe = load_json("results/v5/p2/p2_olmoe-1b-7b.json")

    v4_160_qb = load_json("results/v4/v4_quantile_bpr_pythia160m.json")
    v4_160_sm = load_json("results/v4/v4_pythia160m_summary.json")
    p1_160 = load_json("results/v5/p1/pythia160m_step143000.json")

    v4_6p9_qb = load_json("results/v4/v4_quantile_bpr_pythia6.9b.json")
    v4_6p9_sm = load_json("results/v4/v4_pythia6.9b_summary.json")
    p1_6p9 = load_json("results/v5/p1/pythia6.9b_step143000.json")

    v4_o3_qb = load_json("results/v4/v4_quantile_bpr_olmo3-7b.json")
    v4_o3_sm = load_json("results/v4/v4_olmo3-7b_summary.json")
    p1_o3 = load_json("results/v5/p1/olmo3-7b_stage1-step1413814.json")

    def _p2_expected(d: dict[str, Any]) -> dict[str, float | None]:
        z = d["measurement_C_ablation"]["zero_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
        m = d["measurement_C_ablation"]["mean_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
        return {
            "f1": float(d["measurement_B_f1_init"]["overall"]["top_1pct"]["F1_learned_ratio_mean"]),
            "d_align": float(d["measurement_D_halign"]["Delta_align_5pct_mean"]),
            "rho": float(d["measurement_C_ablation"]["rho_mean_bulk_mean"]),
            "z_nll": float(z["loss_ratio_rot_over_native"]),
            "z_kl": float(z["kl_ratio_rot_over_native"]),
            "m_nll": float(m["loss_ratio_rot_over_native"]),
            "m_kl": float(m["kl_ratio_rot_over_native"]),
            "bpr_top1": float(d["measurement_A_bpr_kl"]["top_1pct"]["BPR_kl_raw_imm"]),
            "bpr_bot92": float(d["measurement_A_bpr_kl"]["bot_92.2pct"]["BPR_kl_raw_imm"]),
            "f3_h9": float(d["measurement_A_bpr_kl"]["bot_92.2pct"]["F3_h9"]),
        }

    def _v4_p1_expected(qb: dict[str, Any], sm: dict[str, Any], p1: dict[str, Any], ckpt_5: str) -> dict[str, float | None]:
        ab = p1["clock3_ablation_922"]
        return {
            "f1": float(qb["measurement_b_f1_init"]["overall"]["top_1pct"]["F1_learned_ratio_mean"]),
            "d_align": float(sm["cohorts"]["rare_tail"]["p2_h_align"]["by_ckpt"][ckpt_5]["probe_minus_neuron_ci"]["mean"]),
            "rho": float(ab["rho_mean"]),
            "z_nll": float(ab["zero_ablation"]["rot_over_nat_delta_nll"]),
            "z_kl": float(ab["zero_ablation"]["rot_over_nat_kl"]),
            "m_nll": float(ab["mean_ablation"]["rot_over_nat_delta_nll"]),
            "m_kl": float(ab["mean_ablation"]["rot_over_nat_kl"]),
            "bpr_top1": float(qb["measurement_a_quantile_bpr"]["overall"]["top_1pct"]["BPR_kl_raw_imm"]),
            "bpr_bot92": float(qb["measurement_a_quantile_bpr"]["overall"]["bot_92.2pct"]["BPR_kl_raw_imm"]),
            "f3_h9": float(qb["measurement_a_quantile_bpr"]["overall"]["bot_92.2pct"]["F3_h9"]),
        }

    moe_lz = p2_moe["measurement_C_ablation"]["layer_wide"]["zero_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
    moe_lm = p2_moe["measurement_C_ablation"]["layer_wide"]["mean_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
    moe_iz = p2_moe["measurement_C_ablation"]["intra_expert"]["zero_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
    moe_im = p2_moe["measurement_C_ablation"]["intra_expert"]["mean_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]

    expected_2a: dict[str, dict[str, float | None]] = {
        "Pythia-70M": _p2_expected(p2_70),
        "Pythia-160M": _v4_p1_expected(v4_160_qb, v4_160_sm, p1_160, "step7000"),
        "Pythia-410M": _p2_expected(p2_410),
        "Pythia-1.4B": _p2_expected(p2_1p4),
        "Pythia-6.9B": _v4_p1_expected(v4_6p9_qb, v4_6p9_sm, p1_6p9, "step7000"),
        "Pythia-12B": _p2_expected(p2_12),
        "OLMo-1-7B": _p2_expected(p2_o1),
        "OLMo-3-7B": _v4_p1_expected(v4_o3_qb, v4_o3_sm, p1_o3, "stage1-step71000"),
        "OLMoE-1B-7B (LW)": {
            "f1": float(p2_moe["measurement_B_f1_init"]["overall"]["total_routed"]["top_1pct"]["F1_learned_ratio_mean"]),
            "d_align": float(p2_moe["measurement_D_halign"]["Delta_align_5pct_mean"]),
            "rho": float(p2_moe["measurement_C_ablation"]["rho_mean_bulk_mean"]),
            "z_nll": float(moe_lz["loss_ratio_rot_over_native"]),
            "z_kl": float(moe_lz["kl_ratio_rot_over_native"]),
            "m_nll": float(moe_lm["loss_ratio_rot_over_native"]),
            "m_kl": float(moe_lm["kl_ratio_rot_over_native"]),
            "bpr_top1": float(p2_moe["measurement_A_bpr_kl"]["total_routed"]["top_1pct"]["BPR_kl_raw_imm"]),
            "bpr_bot92": float(p2_moe["measurement_A_bpr_kl"]["total_routed"]["bot_92.2pct"]["BPR_kl_raw_imm"]),
            "f3_h9": float(p2_moe["measurement_A_bpr_kl"]["total_routed"]["bot_92.2pct"]["F3_h9"]),
        },
        "OLMoE-1B-7B (IE)": {
            "f1": float(p2_moe["measurement_B_f1_init"]["overall"]["intra_expert"]["top_1pct"]["F1_learned_ratio_mean"]),
            "d_align": None,
            "rho": float(p2_moe["measurement_C_ablation"]["rho_mean_bulk_mean"]),
            "z_nll": float(moe_iz["loss_ratio_rot_over_native"]),
            "z_kl": float(moe_iz["kl_ratio_rot_over_native"]),
            "m_nll": float(moe_im["loss_ratio_rot_over_native"]),
            "m_kl": float(moe_im["kl_ratio_rot_over_native"]),
            "bpr_top1": float(p2_moe["measurement_A_bpr_kl"]["intra_expert"]["top_1pct"]["BPR_kl_raw_imm"]),
            "bpr_bot92": float(p2_moe["measurement_A_bpr_kl"]["intra_expert"]["bot_92.2pct"]["BPR_kl_raw_imm"]),
            "f3_h9": float(p2_moe["measurement_A_bpr_kl"]["intra_expert"]["bot_92.2pct"]["F3_h9"]),
        },
    }

    rows_2a = extract_markdown_table(ms_text, "`F1_learned` (`top 1%`)")
    assert len(rows_2a) == 10

    seen_models: list[str] = []
    for row in rows_2a:
        # Strip inline ($N^*$) annotation on Pythia-410M before clean_md strips '*'
        mkey = clean_md(re.sub(r"\s*\(\$N\^\*\$\)", "", row[0])).strip()
        assert mkey in expected_2a, f"Unexpected Table 2A model key: {mkey!r}"
        seen_models.append(mkey)
        exp = expected_2a[mkey]

        assert_close(parse_num(row[3]), exp["f1"], 0.0015, f"Table2A {mkey} F1_learned")  # type: ignore[arg-type]
        if exp["d_align"] is None:
            assert clean_md(row[4]) == "—"
        else:
            assert_close(parse_num(row[4]), exp["d_align"], 0.0005, f"Table2A {mkey} Delta_align")
        assert_close(parse_num(row[5]), exp["rho"], 0.0015, f"Table2A {mkey} rho_mean_bulk")  # type: ignore[arg-type]

        # Zero-ablation cell may carry trailing parenthetical (+X% vs +Y%) on OLMoE rows
        z_head = re.sub(r"\(.*\)$", "", clean_md(row[6])).strip()
        z_nll_ms, z_kl_ms = parse_slash_nums(z_head)
        z_nll_tol = 0.06 if mkey == "OLMoE-1B-7B (LW)" else 0.0015
        z_kl_tol = 0.006 if mkey == "OLMoE-1B-7B (LW)" else 0.0015
        assert_close(z_nll_ms, exp["z_nll"], z_nll_tol, f"Table2A {mkey} zero NLL")  # type: ignore[arg-type]
        assert_close(z_kl_ms, exp["z_kl"], z_kl_tol, f"Table2A {mkey} zero KL")  # type: ignore[arg-type]
        if mkey.startswith("OLMoE-1B-7B"):
            pct_m = re.search(r"\(\+([\d.]+)%\s+vs\s+\+([\d.]+)%\)", clean_md(row[6]))
            assert pct_m is not None, f"Missing OLMoE % parenthetical in {row[6]!r}"
            moe_ref = moe_lz if "(LW)" in mkey else moe_iz
            assert_close(float(pct_m.group(1)), float(moe_ref["pct_loss_increase_native"]), 0.0015, f"Table2A {mkey} nat %")
            assert_close(float(pct_m.group(2)), float(moe_ref["pct_loss_increase_rot"]), 0.0015, f"Table2A {mkey} rot %")

        m_nll_ms, m_kl_ms = parse_slash_nums(row[7])
        assert_close(m_nll_ms, exp["m_nll"], 0.0015, f"Table2A {mkey} mean NLL")  # type: ignore[arg-type]
        assert_close(m_kl_ms, exp["m_kl"], 0.0015, f"Table2A {mkey} mean KL")  # type: ignore[arg-type]

        assert_close(parse_num(row[8]), exp["bpr_top1"], 0.0015, f"Table2A {mkey} top1 BPR_imm")  # type: ignore[arg-type]

        bot_m = re.match(r"^([\d.]+)×?\s*\(([\d.]+)\)$", clean_md(row[9]))
        assert bot_m is not None, f"Could not parse bot_92.2% BPR (F3_h9) from {row[9]!r}"
        assert_close(float(bot_m.group(1)), exp["bpr_bot92"], 0.0015, f"Table2A {mkey} bot92 BPR_imm")  # type: ignore[arg-type]
        assert_close(float(bot_m.group(2)), exp["f3_h9"], 0.0015, f"Table2A {mkey} bot92 F3_h9")  # type: ignore[arg-type]

    assert set(seen_models) == set(expected_2a.keys())

    # Canonical OLMo-3-7B P1 source parity between Table 2A and plot_v5_laws.py::make_fig2
    assert "olmo3-7b_stage1-step1413814.json" in plot_text
    assert_close(2.679, p1_o3["clock3_ablation_922"]["zero_ablation"]["rot_over_nat_delta_nll"], 0.001, "OLMo-3 P1 zero NLL")
    assert_close(3.316, p1_o3["clock3_ablation_922"]["zero_ablation"]["rot_over_nat_kl"], 0.001, "OLMo-3 P1 zero KL")

    # +88.66% matches shard_quantile_ablation.json
    sqa = load_json("results/v5/p3/olmo3-7b/double_dissoc/shard_quantile_ablation.json")
    wiki_delta_pct = float(sqa["conditions"]["all32_q0.922_native"]["wiki_delta_pct_nll"])
    assert "+88.66%" in ms_text
    assert_close(88.66, wiki_delta_pct, 0.005, "OLMo-3.1-RL-Zero all32 bot92.2% WikiText delta NLL %")

    # Haar-Fisher theorem JSON check
    hf = load_json("results/v4/v4_haar_fisher_theorem.json")
    assert hf["all_pass"] is True
    assert float(hf["max_rel_err"]) < 0.01
    assert_close(0.00825, float(hf["max_rel_err"]), 0.00005, "Haar-Fisher max_rel_err")
    assert "0.00825" in ms_text

    # Gate-0 parity ceiling across all P2 & V4 models
    gate0_errs = [
        float(d["gate0"]["max_rel_err"])
        for d in (p2_70, p2_410, p2_1p4, p2_12, p2_o1, p2_moe)
    ] + [
        float(d["meta"]["gate0_parity_max_rel_err"])
        for d in (v4_160_qb, v4_6p9_qb, v4_o3_qb)
    ]
    assert max(gate0_errs) <= 0.0125, f"Gate-0 max_rel_err exceeded 0.0125: {max(gate0_errs)}"
    assert_close(0.0124, max(gate0_errs), 0.0001, "Gate-0 max_rel_err ceiling")


# ---------------------------------------------------------------------------
# Test 5: E2 Part A Table 2B (6 rows) & Part B Table 2C (2x2 + 4L simultaneous)
# ---------------------------------------------------------------------------
def test_e2_domains_table2b_and_padding_bridge_table2c_parity() -> None:
    ms_text = read_text(MS_PATH)
    e2 = load_json("results/v5_2/v5_2_e2_domain_and_padding_bridge.json", strict_finite=True)

    # Part A global gate assertions (48/48 pass, worst_cell_abs_frac_diff == 0.0)
    gates = e2["global_part_a_gates"]
    assert gates["n_layer_cells_checked"] == 48
    assert gates["n_layer_cells_pass"] == 48
    assert gates["n_model_domain_mode_means_checked"] == 12
    assert gates["n_model_domain_mode_means_pass"] == 12
    assert gates["worst_cell_abs_frac_diff"] == 0.0
    assert gates["all_pass"] is True

    # --- Table 2B (all 6 Base/RL x 3-domain rows: RoM + 95% CIs across 4 modes) ---
    pa = e2["part_a_three_domain_single_layer"]
    rows_2b = extract_markdown_table(ms_text, "Model & Domain (`E2` Part A, 4-Layer RoM `[95% CI]`)")
    assert len(rows_2b) == 6

    seen_2b: set[tuple[str, str]] = set()
    for row in rows_2b:
        label = clean_md(row[0])
        mkey = "rl_zero_math" if label.startswith("RL-Zero") else "base"
        dom_m = re.search(r"\b(D_pre|D_math|D_code)\b", label)
        assert dom_m is not None, f"Could not parse domain from Table 2B row: {row[0]!r}"
        dom = dom_m.group(1)
        seen_2b.add((mkey, dom))

        flm = pa[mkey][dom]["four_layer_mean"]
        mode_specs = [
            (1, "zero", "ratio_of_means_rot_over_nat_kl", "rot_over_nat_kl_ci95"),
            (2, "zero", "ratio_of_means_rot_energy_over_nat_kl", "rot_energy_over_nat_kl_ci95"),
            (3, "cond_mean", "ratio_of_means_rot_over_nat_kl", "rot_over_nat_kl_ci95"),
            (4, "cond_mean", "ratio_of_means_rot_energy_over_nat_kl", "rot_energy_over_nat_kl_ci95"),
        ]
        for col_idx, mode, val_key, ci_key in mode_specs:
            val_ms, lo_ms, hi_ms = parse_val_and_ci(row[col_idx])
            val_js = float(flm[mode][val_key]["mean"])
            lo_js, hi_js = [float(x) for x in flm[mode]["cluster_bootstrap"][ci_key]]
            tag = f"Table2B {mkey}/{dom}/{mode}/{val_key}"
            assert_close(val_ms, val_js, 0.00055, f"{tag} point")
            assert_close(lo_ms, lo_js, 0.00055, f"{tag} ci_low")
            assert_close(hi_ms, hi_js, 0.00055, f"{tag} ci_high")

    assert len(seen_2b) == 6

    # --- Table 2C (4 2x2 rows unmasked & masked + 4L simultaneous row) ---
    pb = e2["part_b_padding_factorial_bridge"]
    rows_2c = extract_markdown_table(ms_text, "Calibration / Scoring Support (`E2` Part B, 4L RoM `zero / cond_mean`)")
    assert len(rows_2c) == 5

    cell_map = {
        "real / real": "f_cal_real_score_real",
        "all / real": "f_cal_all_score_real",
        "real / all": "f_cal_real_score_all",
        "all / all": "f_cal_all_score_all",
    }

    for row in rows_2c[:4]:
        lbl = clean_md(row[0])
        matched = [ck for prefix, ck in cell_map.items() if lbl.startswith(prefix)]
        assert len(matched) == 1, f"Unrecognized Table 2C row: {row[0]!r}"
        ck = matched[0]

        col_specs = [
            (1, "base", "factorial_2x2"),
            (2, "rl_zero_math", "factorial_2x2"),
            (3, "base", "factorial_2x2_masked"),
            (4, "rl_zero_math", "factorial_2x2_masked"),
        ]
        for col_idx, mkey, branch in col_specs:
            z_ms, c_ms = parse_slash_nums(row[col_idx])
            cell_d = pb[mkey][branch][ck]["four_layer_mean"]
            assert_close(z_ms, float(cell_d["zero"]["ratio_of_means_rot_over_nat_kl"]["mean"]), 0.0015, f"Table2C {ck} {mkey} {branch} zero")
            assert_close(c_ms, float(cell_d["cond_mean"]["ratio_of_means_rot_over_nat_kl"]["mean"]), 0.0015, f"Table2C {ck} {mkey} {branch} cond")

    # Row 5: 4L simultaneous (zero / cond / uncond)
    sim_row = rows_2c[4]
    assert "4L simultaneous" in clean_md(sim_row[0])
    for col_idx, mkey in ((1, "base"), (2, "rl_zero_math")):
        z_ms, c_ms, u_ms = parse_slash_nums(sim_row[col_idx], expected_n=3)
        modes = pb[mkey]["factorial_2x2"]["f_cal_all_score_all_4layer_simultaneous"]["modes"]
        assert_close(z_ms, float(modes["zero"]["rot_over_nat_kl"]["mean"]), 0.0015, f"Table2C 4L {mkey} zero")
        assert_close(c_ms, float(modes["cond_mean"]["rot_over_nat_kl"]["mean"]), 0.0015, f"Table2C 4L {mkey} cond")
        assert_close(u_ms, float(modes["uncond_mean_v5_diag"]["rot_over_nat_kl"]["mean"]), 0.0015, f"Table2C 4L {mkey} uncond")
    assert clean_md(sim_row[3]) == "—" and clean_md(sim_row[4]) == "—"

    # arm1 == arm1b bitwise 0.0 check on real tokens for both Base and RL-Zero
    for mkey in ("base", "rl_zero_math"):
        meq = pb[mkey]["masking_equivalence"]
        assert meq["logit_parity"]["max_abs_real_logit_diff_arm1_vs_arm1b"] == 0.0
        assert meq["logit_parity"]["mean_abs_real_logit_diff_arm1_vs_arm1b"] == 0.0
        for mode in ("zero", "cond_mean"):
            assert meq["arm1_vs_arm1b"]["by_mode"][mode]["kl_nat_abs_diff"] == 0.0
            assert meq["arm1_vs_arm1b"]["by_mode"][mode]["rot_over_nat_rel_diff"] == 0.0

    # Verify [1.555, 1.758] CI belongs to RoM 1.655 (not MoL 1.894)
    arm0_z = pb["base"]["arms"]["arm0_unpadded_clean"]["four_layer_mean"]["zero"]
    rom_val = float(arm0_z["ratio_of_means_rot_over_nat_kl"]["mean"])
    mol_val = float(arm0_z["mean_of_layer_rot_over_nat_kl"]["mean"])
    ci_lo, ci_hi = [float(x) for x in arm0_z["cluster_bootstrap"]["rot_over_nat_kl_ci95"]]
    assert_close(1.655, rom_val, 0.001, "Part B arm0 Base zero RoM")
    assert_close(1.894, mol_val, 0.001, "Part B arm0 Base zero MoL")
    assert_close(1.555, ci_lo, 0.001, "Part B arm0 Base zero CI low")
    assert_close(1.758, ci_hi, 0.001, "Part B arm0 Base zero CI high")
    assert ci_lo < rom_val < ci_hi < mol_val


# ---------------------------------------------------------------------------
# Test 6: E4 Part 1 Tables 3A (11 transitions) & 3B (6 BF16->BF16 nulls)
# ---------------------------------------------------------------------------
def test_e4_part1_tables_3a_3b_and_bf16_nulls_parity() -> None:
    ms_text = read_text(MS_PATH)
    e4 = load_json("results/v5_2/v5_2_e4_bf16_null_and_fp32_fisher.json", strict_finite=True)
    p3_atlas = load_json("results/v5/p3/p3_olmo3-7b_atlas_summary.json")
    p3_spec = load_json("results/v5/p3/olmo3-7b/spectral_regate/shard_delocalization.json")
    c3 = load_json("results/v5_1/v5_1_c3_olmo2_posttrain_replication.json")

    trans = e4["part1_c3_hardened"]["transitions"]

    def _olmo3_jaccard(stage: str) -> float:
        layers = p3_atlas["stages"][stage]["corpora"]["D_pre"]["layers"]
        return float(np.mean([layers[l]["jaccard_stage1_top1pct_mean"] for l in ("4", "12", "20", "28")]))

    def _olmo2_jaccard(stage: str) -> float:
        return float(c3["stages"][stage]["summary_across_layers"]["jaccard_stage1_top1pct_mean"])

    # --- Table 3A (2 Stage-1/2 OLMo-3 rows + 9 E4 transitions) ---
    rows_3a = extract_markdown_table(ms_text, "Lineage & Transition (`Native Dtype`)")
    assert len(rows_3a) == 11

    e4_row_keys: list[tuple[str, str, str, str]] = [
        # (ms_substr, e4_key_or_special, src_stage, dst_stage)
        ("OLMo-3 stage1→stage2", "__p3_stage1_stage2__", "stage1", "stage2"),
        ("OLMo-3 stage2→base", "__p3_stage2_base__", "stage2", "base"),
        ("OLMo-3 base→sft", "olmo3:base->sft", "base", "sft"),
        ("OLMo-3 sft→dpo", "olmo3:sft->dpo", "sft", "dpo"),
        ("OLMo-3 dpo→rlvr", "olmo3:dpo->rlvr", "dpo", "rlvr"),
        ("OLMo-3 base→rl_zero", "olmo3:base->rl_zero_math", "base", "rl_zero_math"),
        ("OLMo-2 stage1→base", "olmo2:stage1->base", "stage1", "base"),
        ("OLMo-2 base→sft", "olmo2:base->sft", "base", "sft"),
        ("OLMo-2 sft→dpo", "olmo2:sft->dpo", "sft", "dpo"),
        ("OLMo-2 dpo→rlvr", "olmo2:dpo->rlvr", "dpo", "rlvr"),
        ("OLMo-2 base→rlvr", "olmo2:base->rlvr", "base", "rlvr"),
    ]

    o3_sft_geo = float(trans["olmo3:base->sft"]["summary_across_layers"]["d_ang_geodesic_mean"])
    o2_sft_geo = float(trans["olmo2:base->sft"]["summary_across_layers"]["d_ang_geodesic_mean"])

    for row, (expected_prefix, key, src_st, dst_st) in zip(rows_3a, e4_row_keys):
        lbl = clean_md(row[0])
        assert lbl.startswith(expected_prefix), f"Row order mismatch in Table 3A: got {lbl!r}, expected {expected_prefix!r}"

        # Parse geodesic rad & deg
        ang_m = re.match(r"^([\d.]+)\s*\(([\d.]+)°\)$", clean_md(row[1]))
        assert ang_m is not None, f"Could not parse geodesic angle cell: {row[1]!r}"
        rad_ms, deg_ms = float(ang_m.group(1)), float(ang_m.group(2))
        drad_ms = parse_num(row[2])

        # Parse J_stage1 Start -> End
        j_parts = [p.strip() for p in clean_md(row[7]).split("→")]
        assert len(j_parts) == 2
        j_start_ms, j_end_ms = float(j_parts[0]), float(j_parts[1])
        j_fn = _olmo3_jaccard if expected_prefix.startswith("OLMo-3") else _olmo2_jaccard
        assert_close(j_start_ms, j_fn(src_st), 0.00055, f"Table3A {key} J_start")
        assert_close(j_end_ms, j_fn(dst_st), 0.00015, f"Table3A {key} J_end")

        if key in ("__p3_stage1_stage2__", "__p3_stage2_base__"):
            trk = "stage1->stage2" if key == "__p3_stage1_stage2__" else "stage2->base"
            tr = p3_atlas["stages"][dst_st]["transitions"][trk]
            mean_chord = float(np.mean([tr[l]["mean_d_ang"] for l in ("4", "12", "20", "28")]))
            mean_drad = float(np.mean([tr[l]["mean_d_rad"] for l in ("4", "12", "20", "28")]))
            jensen_lb = 2.0 * math.asin(mean_chord / 2.0)
            # Exact per-neuron mean geodesic >= 2*arcsin(mean_chord/2) by convexity of arcsin, within 0.0005 rad
            assert jensen_lb <= rad_ms + 1e-4 and abs(rad_ms - jensen_lb) <= 0.0005, (
                f"Table3A {trk} geodesic {rad_ms} inconsistent with chordal {mean_chord} (lb {jensen_lb})"
            )
            assert_close(deg_ms, math.degrees(rad_ms), 0.015, f"Table3A {trk} deg vs rad")
            assert_close(drad_ms, mean_drad, 0.000015, f"Table3A {trk} d_rad")
            if key == "__p3_stage1_stage2__":
                ps2 = p3_spec["transitions"]["stage2"]
                prs = [ps2[l][p]["eff_rank_pr"] for l in ("4", "12", "20", "28") for p in ("gate_proj", "up_proj", "down_proj")]
                ks = [ps2[l][p]["median_excess_kurtosis"] for l in ("4", "12", "20", "28") for p in ("gate_proj", "up_proj", "down_proj")]
                pr_m = re.match(r"^([\d,]+\.\d+)\s*\(([\d,]+)–([\d,]+)\)$", clean_md(row[4]))
                assert pr_m is not None
                assert_close(parse_num(pr_m.group(1)), float(np.mean(prs)), 0.15, "Table3A stage1->stage2 PR mean")
                assert_close(parse_num(pr_m.group(2)), min(prs), 1.0, "Table3A stage1->stage2 PR min")
                assert_close(parse_num(pr_m.group(3)), max(prs), 1.0, "Table3A stage1->stage2 PR max")
                km = re.match(r"^([\d.]+)\s*/\s*—\s*\((\d+)/12\)$", clean_md(row[6]))
                assert km is not None
                assert_close(float(km.group(1)), float(np.median(ks)), 0.0015, "Table3A stage1->stage2 kurt med")
                assert int(km.group(2)) == sum(x < 3.0 for x in ks)
            continue

        # Standard E4 transition
        td = trans[key]
        sal = td["summary_across_layers"]
        spec = td["spectral_overall"]
        rad_js = float(sal["d_ang_geodesic_mean"])
        deg_js = float(sal["d_ang_geodesic_mean_deg"])
        rad_tol = 0.0000015 if rad_js < 0.01 else 0.00015
        deg_tol = 0.00015 if deg_js < 1.0 else 0.015
        assert_close(rad_ms, rad_js, rad_tol, f"Table3A {key} geodesic rad")
        assert_close(deg_ms, deg_js, deg_tol, f"Table3A {key} geodesic deg")
        assert_close(drad_ms, float(sal["d_rad_mean"]), 0.000015, f"Table3A {key} d_rad")

        # Cliff vs. SFT
        cliff_cell = clean_md(row[3])
        if cliff_cell != "—":
            sft_ref = o3_sft_geo if key.startswith("olmo3:") else o2_sft_geo
            assert_close(parse_num(cliff_cell), sft_ref / rad_js, 0.0501, f"Table3A {key} cliff vs SFT")

        # PR_obs (min – max)
        pr_m = re.match(r"^([\d,]+\.\d+)\s*\(([\d,.]+)–([\d,.]+)\)$", clean_md(row[4]))
        assert pr_m is not None, f"Could not parse PR_obs cell: {row[4]!r}"
        assert_close(parse_num(pr_m.group(1)), float(spec["mean_eff_rank_pr"]), 0.15, f"Table3A {key} PR mean")
        min_tol = 0.15 if "." in pr_m.group(2) else 1.0
        max_tol = 0.15 if "." in pr_m.group(3) else 1.0
        assert_close(parse_num(pr_m.group(2)), float(spec["min_eff_rank_pr"]), min_tol, f"Table3A {key} PR min")
        assert_close(parse_num(pr_m.group(3)), float(spec["max_eff_rank_pr"]), max_tol, f"Table3A {key} PR max")

        # PR Model A (for BF16->BF16 transitions)
        pr_a_cell = clean_md(row[5])
        if td["dtype_audit"]["is_bf16_to_bf16"]:
            assert_close(parse_num(pr_a_cell), float(td["model_a_global_bf16_null"]["mean_eff_rank_pr"]["mean"]), 0.15, f"Table3A {key} PR Model A")
        else:
            assert pr_a_cell == "—"

        # Kurtosis Med / Mean (<3)
        km = re.match(r"^([\d.]+)\s*/\s*([\d.]+)\s*\((\d+)/12\)$", clean_md(row[6]))
        assert km is not None, f"Could not parse Kurtosis cell: {row[6]!r}"
        assert_close(float(km.group(1)), float(spec["median_of_matrix_median_kurtosis"]), 0.0015, f"Table3A {key} kurt med")
        assert_close(float(km.group(2)), float(spec["mean_of_matrix_median_kurtosis"]), 0.0015, f"Table3A {key} kurt mean")
        assert int(km.group(3)) == int(spec["n_matrices_median_kurt_lt_3"])

    # --- Table 3B (6 BF16->BF16 quantization null rows) ---
    rows_3b = extract_markdown_table(ms_text, "Transition (`BF16→BF16`)")
    assert len(rows_3b) == 6

    bf16_map = {
        "OLMo-2 sft→dpo": "olmo2:sft->dpo",
        "OLMo-2 dpo→rlvr": "olmo2:dpo->rlvr",
        "OLMo-3 base→sft": "olmo3:base->sft",
        "OLMo-3 sft→dpo": "olmo3:sft->dpo",
        "OLMo-3 dpo→rlvr": "olmo3:dpo->rlvr",
        "OLMo-3 base→rl_zero": "olmo3:base->rl_zero_math",
    }

    seen_3b: set[str] = set()
    for row in rows_3b:
        lbl = clean_md(row[0])
        assert lbl in bf16_map, f"Unexpected Table 3B transition: {lbl!r}"
        key = bf16_map[lbl]
        seen_3b.add(key)
        td = trans[key]
        assert td["dtype_audit"]["is_bf16_to_bf16"] is True

        fc_obs, fc_a = parse_slash_nums(row[1])
        assert_close(fc_obs, float(td["bf16_ulp_forensics_overall"]["frac_changed"]), 0.0015, f"Table3B {key} frac_changed obs")
        assert_close(fc_a, float(td["model_a_global_bf16_null"]["frac_changed"]["mean"]), 0.0015, f"Table3B {key} frac_changed Model A")

        sp_obs, sp_a = parse_slash_nums(row[2])
        assert_close(sp_obs, float(td["summary_across_layers"]["obs_param_spearman_abs_w_vs_dw2_mean"]), 0.0015, f"Table3B {key} sp(|W|,dW2) obs")
        assert_close(sp_a, float(td["model_a_global_bf16_null"]["param_spearman_abs_w_vs_dw2"]["mean"]), 0.0015, f"Table3B {key} sp(|W|,dW2) Model A")

        r_m = re.match(r"^([\d.]+)\s*/\s*([\d.]+)\s*/\s*([\d.]+)\s*\(([\d.]+)×\)$", clean_md(row[3]))
        assert r_m is not None, f"Could not parse R_obs/R_cont/R_B cell: {row[3]!r}"
        r_obs_ms, r_cont_ms, r_b_ms, r_ratio_ms = [float(g) for g in r_m.groups()]
        r_tol = 0.006 if r_obs_ms < 20 else 0.06
        assert_close(r_obs_ms, float(td["summary_across_layers"]["R_ang_rad_obs_ratio_of_medians"]), r_tol, f"Table3B {key} R_obs")
        assert_close(r_cont_ms, float(td["continuous_isotropic_null"]["R_null_ratio_of_medians"]["mean"]), r_tol, f"Table3B {key} R_cont")
        assert_close(r_b_ms, float(td["model_b_per_neuron_bf16_null"]["R_ang_rad_ratio_of_medians"]["mean"]), r_tol, f"Table3B {key} R_ModelB")
        assert_close(r_ratio_ms, float(td["model_b_per_neuron_bf16_null"]["R_obs_over_R_model_b_ratio_of_medians"]["mean"]), 0.0015, f"Table3B {key} Obs/B")

        mc_ms = parse_num(row[4])
        mc_tol = 0.0015 if key == "olmo3:base->sft" else 0.015
        assert_close(mc_ms, float(td["model_c_lowrank_bf16_inflation"]["r16"]["mean_rank_inflation_ratio"]), mc_tol, f"Table3B {key} Model C r16")

        k_obs, k_a = parse_slash_nums(row[5])
        assert_close(k_obs, float(td["spectral_overall"]["median_of_matrix_median_kurtosis"]), 0.0015, f"Table3B {key} kurt obs")
        assert_close(k_a, float(td["model_a_global_bf16_null"]["median_of_matrix_median_kurtosis"]["mean"]), 0.0015, f"Table3B {key} kurt Model A")

    assert len(seen_3b) == 6


# ---------------------------------------------------------------------------
# Test 7: E4 Part 2 & Neuron-Level bf16 Null Table 3C (8 corpus x estimator rows)
# ---------------------------------------------------------------------------
def test_e4_part2_and_neuron_null_table3c_parity() -> None:
    ms_text = read_text(MS_PATH)
    e4 = load_json("results/v5_2/v5_2_e4_bf16_null_and_fp32_fisher.json", strict_finite=True)
    e4n = load_json("results/v5_2/v5_2_e4_neuron_level_bf16_null.json", strict_finite=True)

    # Cross-artifact parity gate between E4 Part 2 and neuron-null add-on
    par = e4n["parity_vs_e4_json"]
    assert float(par["max_abs_rho_diff"]) < 1e-6
    assert float(par["max_abs_pi_diff"]) == 0.0

    rows_3c = extract_markdown_table(ms_text, "Corpus & Estimator")
    assert len(rows_3c) == 8

    def _parse_obs_vs_null(cell: str) -> tuple[float, float, float, float]:
        s = clean_md(cell)
        m = re.match(
            r"^([+-]?[\d.]+)\s*\(\s*([+-]?[\d.]+)\s*\[\s*([+-]?[\d.]+)\s*,\s*([+-]?[\d.]+)\s*\]\s*\)$",
            s,
        )
        assert m is not None, f"Could not parse 'obs (null [lo, hi])' from {cell!r}"
        return tuple(float(g) for g in m.groups())  # type: ignore[return-value]

    seen_3c: set[tuple[str, str]] = set()
    for row in rows_3c:
        lbl = clean_md(row[0])
        corpus = "gsm8k_cot" if lbl.startswith("GSM8K") else "wikitext"
        est_m = re.search(r"\b(F_exact_tok|F_true_sampled_tok|F_pos_local_diag|F_seq_mean)\b", lbl)
        assert est_m is not None, f"Could not parse estimator from Table 3C row: {row[0]!r}"
        est = est_m.group(1)
        seen_3c.add((corpus, est))

        e4_est = e4["part2_c4_hardened"]["corpora"][corpus]["estimators"][est]
        e4n_est = e4n["corpora"][corpus]["estimators"][est]["layer_macro_means"]
        rlz = e4n_est["base_to_rl_zero_math"]
        sft = e4n_est["base_to_think_sft"]
        tag = f"Table3C {corpus}/{est}"

        # SB(mean) / mean(SB)
        sb_of_mean_ms, mean_of_sb_ms = parse_slash_nums(row[1])
        rel = e4_est["split_half_reliability"]
        mean_of_sb_js = float(np.mean([rel["by_layer"][l]["neuron_F_jj_total"]["r_SB"] for l in ("L4", "L12", "L20", "L28")]))
        assert_close(sb_of_mean_ms, float(rel["mean_neuron_r_SB"]), 0.000501, f"{tag} SB(mean)")
        assert_close(mean_of_sb_ms, mean_of_sb_js, 0.000501, f"{tag} mean(SB)")

        # RL-Zero Macro rho + Model A mean [min, max], n > A max (moved under Macro rho column)
        m_macro = re.match(
            r"^([+-]?[\d.]+)\s*\(\s*([+-]?[\d.]+)\s*\[\s*([+-]?[\d.]+)\s*,\s*([+-]?[\d.]+)\s*\]\s*,\s*(\d+)/4\s*\)$",
            clean_md(row[2]),
        )
        assert m_macro is not None, f"Could not parse RL-Zero Macro rho cell: {row[2]!r}"
        obs_m, ma_m, ma_lo, ma_hi = [float(g) for g in m_macro.groups()[:4]]
        n_gt_a_ms = int(m_macro.group(5))
        assert_close(obs_m, float(rlz["obs_macro_spearman"]), 0.00055, f"{tag} RL macro rho")
        assert_close(ma_m, float(rlz["model_a_null_macro_spearman"]["mean"]), 0.00055, f"{tag} RL Model A mean")
        assert_close(ma_lo, float(rlz["model_a_null_macro_spearman"]["min"]), 0.00055, f"{tag} RL Model A min")
        assert_close(ma_hi, float(rlz["model_a_null_macro_spearman"]["max"]), 0.00055, f"{tag} RL Model A max")
        assert n_gt_a_ms == int(rlz["n_layers_obs_gt_model_a_max"]), f"{tag} n_layers > A max mismatch"

        # RL-Zero Decile rho + Model A mean [min, max]
        obs_d, mad_m, mad_lo, mad_hi = _parse_obs_vs_null(row[3])
        assert_close(obs_d, float(rlz["obs_macro_decile_stratified_spearman"]), 0.00055, f"{tag} RL decile rho")
        assert_close(mad_m, float(rlz["model_a_null_macro_decile_stratified_spearman"]["mean"]), 0.00055, f"{tag} RL decile A mean")
        assert_close(mad_lo, float(rlz["model_a_null_macro_decile_stratified_spearman"]["min"]), 0.00055, f"{tag} RL decile A min")
        assert_close(mad_hi, float(rlz["model_a_null_macro_decile_stratified_spearman"]["max"]), 0.00055, f"{tag} RL decile A max")

        # RL-Zero Pi_loc (standalone column; verify Pi_loc > Model A max in 4/4 layers across all rows)
        assert_close(parse_num(row[4]), float(rlz["obs_macro_pi_loc"]), 0.00055, f"{tag} RL Pi_loc")
        per_layer_e4n = e4n["corpora"][corpus]["estimators"][est]["per_layer"]
        n_pi_gt_a = sum(
            float(per_layer_e4n[l]["transitions"]["base_to_rl_zero_math"]["obs_pi_loc"])
            > float(per_layer_e4n[l]["transitions"]["base_to_rl_zero_math"]["model_a_null_pi_loc"]["max"])
            for l in ("L4", "L12", "L20", "L28")
        )
        assert n_pi_gt_a == 4, f"{tag} expected Pi_loc > Model A max in 4/4 layers, got {n_pi_gt_a}/4"

        # SFT Macro rho / Pi_loc
        sft_rho_ms, sft_pi_ms = parse_slash_nums(row[5])
        assert_close(sft_rho_ms, float(sft["obs_macro_spearman"]), 0.00055, f"{tag} SFT macro rho")
        assert_close(sft_pi_ms, float(sft["obs_macro_pi_loc"]), 0.00055, f"{tag} SFT Pi_loc")

        # Within-|W|-bin param rho (RL / SFT)
        p_rl_ms, p_sft_ms = parse_slash_nums(row[6])
        e4_tr = e4_est["layer_macro_means"]["transitions"]
        assert_close(p_rl_ms, float(e4_tr["base_to_rl_zero_math"]["mean_param_within_bin_weighted_spearman_F_vs_dw2"]), 0.000055, f"{tag} param bin RL")
        assert_close(p_sft_ms, float(e4_tr["base_to_think_sft"]["mean_param_within_bin_weighted_spearman_F_vs_dw2"]), 0.000055, f"{tag} param bin SFT")

    assert len(seen_3c) == 8


# ---------------------------------------------------------------------------
# Test 8: E3 Transplants Table 3D, Clean Exclusion/Hardware Bridge, & Phase 3 Table 3E
# ---------------------------------------------------------------------------
def test_e3_transplants_table3d_bridge_and_phase3_table3e_parity() -> None:
    ms_text = read_text(MS_PATH)
    e3 = load_json("results/v5_2/v5_2_e3_causal_transplants_clean.json", strict_finite=True)
    e3b = load_json("results/v5_2/v5_2_e3_clean_exclusion_and_parity_bridge.json", strict_finite=True)
    e3m = load_json("results/v5_2/v5_2_e3_pass1_markdown_sensitivity.json", strict_finite=True)

    # --- Policy 1 & Policy 2 exact element-count partition sums + zero overlap/ineligible ---
    total_elements = 32 * 204563 * 11008
    assert total_elements == 72058544128

    p1_z1 = e3b["arms"]["sym_excl__zone1"]
    p1_z2 = e3b["arms"]["sym_excl__zone2_all"]
    p1_z2m = e3b["arms"]["sym_excl__zone2_postnorm_matched"]
    assert p1_z1["total_cot_tokens"] == 204563
    assert p1_z1["total_ineligible_cot_layer_tokens"] == 11870
    assert p1_z1["total_mask_ones_cot"] == 5395088420
    assert p1_z2["total_mask_ones_cot"] == 66532790748
    assert p1_z1["total_mask_ones_cot"] + p1_z2["total_mask_ones_cot"] + 11870 * 11008 == total_elements
    assert p1_z2["total_overlap_with_orig_z1_cot"] == 0
    assert p1_z2m["total_overlap_with_orig_z1_cot"] == 0
    for arm in (p1_z1, p1_z2, p1_z2m):
        assert arm["total_mask_ones_on_ineligible_cot"] == 0

    p2_z1 = e3b["arms"]["unfiltered__zone1"]
    p2_z2 = e3b["arms"]["unfiltered__zone2_all"]
    p2_z2m = e3b["arms"]["unfiltered__zone2_postnorm_matched"]
    assert p2_z1["total_mask_ones_cot"] == 5466461053
    assert p2_z2["total_mask_ones_cot"] == 66592083075
    assert p2_z1["total_mask_ones_cot"] + p2_z2["total_mask_ones_cot"] == total_elements
    assert p2_z2["total_overlap_with_orig_z1_cot"] == 0
    assert p2_z2m["total_overlap_with_orig_z1_cot"] == 0
    for arm in (p2_z1, p2_z2, p2_z2m):
        assert arm["total_mask_ones_on_ineligible_cot"] == 0

    # Single-hardware KL parity bridge <= 3.3e-8
    parity = e3b["single_hardware_parity_vs_e3_json"]
    assert len(parity) == 6
    for arm_name, pinfo in parity.items():
        assert float(pinfo["abs_diff"]) <= 3.3e-8, f"Hardware parity exceeded 3.3e-8 for {arm_name}: {pinfo['abs_diff']}"

    # --- Table 3D (all 19 rows = 21 arms against E3 & E3 Bridge) ---
    rows_3d = extract_markdown_table(ms_text, "Causal Transplant Arm (Hardware Source)")
    assert len(rows_3d) == 19

    def _lookup_3d(source: str, arm_key: str) -> tuple[float, float, float, float, float]:
        if source == "e3b":
            bs = e3b["bootstrap_summary"][arm_key]
            rms = float(e3b["arms"][arm_key]["macro_post_rmsnorm_write_rms"])
        else:
            bs = e3["kl_eval"]["bootstrap_summary"][arm_key]
            rms = _get_e3_arm_rms(e3["kl_eval"]["arms"][arm_key])
        return (
            float(bs["macro_kl"]),
            float(bs["macro_kl_closure"]) * 100.0,
            float(bs["macro_kl_closure_95ci"][0]) * 100.0,
            float(bs["macro_kl_closure_95ci"][1]) * 100.0,
            rms,
        )

    expected_3d_rows: list[tuple[str, list[tuple[str, str]]]] = [
        ("base", [("e3", "base")]),
        ("full_mlp_weight_swap", [("e3", "full_mlp_weight_swap")]),
        ("non_mlp_only", [("e3", "non_mlp_only"), ("e3", "attn_only")]),
        ("sym_excl__random_92.2_s42", [("e3b", "sym_excl__random_92.2_s42")]),
        ("sym_excl__zone2_all", [("e3b", "sym_excl__zone2_all")]),
        ("sym_excl__zone1", [("e3b", "sym_excl__zone1")]),
        ("sym_excl__zone2_postnorm_matched", [("e3b", "sym_excl__zone2_postnorm_matched")]),
        ("zone1_pthin_to_zone2", [("e3", "zone1_pthin_to_zone2")]),
        ("zone1_alpha0.5", [("e3", "zone1_alpha0.5")]),
        ("zone2_sub7.8_top_band", [("e3", "zone2_sub7.8_top_band")]),
        ("random_7.8", [("e3", "random_7.8")]),
        ("static_top7.8_f1", [("e3", "static_top7.8_f1")]),
        ("static_rand7.8", [("e3", "static_rand7.8")]),
        ("zone2_sub7.8_rand", [("e3", "zone2_sub7.8_rand")]),
        ("gate_only", [("e3", "gate_only"), ("e3", "up_only")]),
        ("down_only", [("e3", "down_only")]),
        ("gate_postnorm_matched", [("e3", "gate_postnorm_matched")]),
        ("up_postnorm_matched", [("e3", "up_postnorm_matched")]),
        ("gate_and_down", [("e3", "gate_and_down")]),
    ]

    for row, (needle, arm_specs) in zip(rows_3d, expected_3d_rows):
        assert needle in clean_md(row[0]), f"Table 3D row mismatch: expected {needle!r} in {row[0]!r}"
        if len(arm_specs) == 2:
            kl_pair = parse_slash_nums(row[1])
            cl_pair = parse_slash_nums(row[2])
            rms_pair = parse_slash_nums(row[3])
            for idx, (src, akey) in enumerate(arm_specs):
                kl_js, cl_js, _, _, rms_js = _lookup_3d(src, akey)
                assert_close(kl_pair[idx], kl_js, 0.0000015, f"Table3D {akey} macro KL")
                assert_close(cl_pair[idx], cl_js, 0.015, f"Table3D {akey} KL closure %")
                assert_close(rms_pair[idx], rms_js, 0.000015, f"Table3D {akey} write RMS")
        else:
            src, akey = arm_specs[0]
            kl_js, cl_js, lo_js, hi_js, rms_js = _lookup_3d(src, akey)
            assert_close(parse_num(row[1]), kl_js, 0.0000015, f"Table3D {akey} macro KL")
            assert_close(parse_num(row[3]), rms_js, 0.000015, f"Table3D {akey} write RMS")
            cl_cell = clean_md(row[2])
            if "[" in cl_cell:
                cl_ms, lo_ms, hi_ms = parse_val_and_ci(cl_cell)
                assert_close(cl_ms, cl_js, 0.015, f"Table3D {akey} KL closure %")
                assert_close(lo_ms, lo_js, 0.015, f"Table3D {akey} CI low")
                assert_close(hi_ms, hi_js, 0.015, f"Table3D {akey} CI high")
            else:
                assert_close(parse_num(cl_cell), cl_js, 0.015, f"Table3D {akey} KL closure %")

    # Verify Policy 1 & Policy 2 matched-write paired advantage and Policy 2 inline closures
    p1_cmp = e3b["paired_comparisons"]["sym_excl__zone1__vs__sym_excl__zone2_postnorm_matched"]
    p2_cmp = e3b["paired_comparisons"]["unfiltered__zone1__vs__unfiltered__zone2_postnorm_matched"]
    assert_close(10.59, float(p1_cmp["macro_closure_diff_a_minus_b"]) * 100.0, 0.006, "Policy 1 Z1-Z2 matched diff pp")
    assert_close(10.08, float(p1_cmp["macro_closure_diff_95ci"][0]) * 100.0, 0.006, "Policy 1 Z1-Z2 matched CI low")
    assert_close(11.08, float(p1_cmp["macro_closure_diff_95ci"][1]) * 100.0, 0.006, "Policy 1 Z1-Z2 matched CI high")
    assert_close(9.73, float(p2_cmp["macro_closure_diff_a_minus_b"]) * 100.0, 0.006, "Policy 2 Z1-Z2 matched diff pp")
    assert_close(45.00, float(e3b["bootstrap_summary"]["unfiltered__zone2_all"]["macro_kl_closure"]) * 100.0, 0.006, "Policy 2 Z2 all closure")
    assert_close(39.02, float(e3b["bootstrap_summary"]["unfiltered__zone1"]["macro_kl_closure"]) * 100.0, 0.006, "Policy 2 Z1 closure")
    assert_close(29.30, float(e3b["bootstrap_summary"]["unfiltered__zone2_postnorm_matched"]["macro_kl_closure"]) * 100.0, 0.006, "Policy 2 Z2 matched closure")

    # --- Table 3E (all 6 Phase 3 arms: tokens, Wilcoxon p, EOS/capped, strict & markdown pass@1) ---
    rows_3e = extract_markdown_table(ms_text, "Median / Mean Gen Tokens")
    assert len(rows_3e) == 6

    p3_arms = e3["pass1_eval"]["arms"]
    base_toks = [int(r["n_gen_tokens"]) for r in p3_arms["base"]["records"]]
    md_line = e3m["modes"]["markdown_line_only"]["test_arms"]
    md_inline = e3m["modes"]["markdown_line_and_inline"]["test_arms"]

    def _parse_pass1_cell(cell: str) -> tuple[int, int, float, int | None]:
        s = clean_md(cell)
        m = re.match(r"^(\d+)/(\d+)\s*\(([\d.]+)%(?:,\s*([+-]\d+))?\)$", s)
        assert m is not None, f"Could not parse pass@1 cell: {cell!r}"
        return int(m.group(1)), int(m.group(2)), float(m.group(3)), (int(m.group(4)) if m.group(4) else None)

    seen_3e: list[str] = []
    for row in rows_3e:
        arm_key = clean_md(row[0]).split()[0]
        assert arm_key in p3_arms, f"Unexpected Table 3E arm: {arm_key!r}"
        seen_3e.append(arm_key)

        summ = p3_arms[arm_key]["summary"]
        med_ms, mean_ms = parse_slash_nums(row[1])
        assert_close(med_ms, float(summ["median_gen_tokens"]), 0.055, f"Table3E {arm_key} median tokens")
        assert_close(mean_ms, float(summ["mean_gen_tokens"]), 0.055, f"Table3E {arm_key} mean tokens")

        p_cell = clean_md(row[2])
        if arm_key == "base":
            assert p_cell == "—"
        else:
            arm_toks = [int(r["n_gen_tokens"]) for r in p3_arms[arm_key]["records"]]
            _, p_js = stats.wilcoxon(arm_toks, base_toks)
            p_ms = float(p_cell)
            rel_err = abs(p_ms - float(p_js)) / float(p_js)
            assert rel_err <= 0.15, f"Table3E {arm_key} Wilcoxon p mismatch: MS={p_ms} vs computed={p_js:.3e}"

        eos_ms, cap_ms = [int(x) for x in parse_slash_nums(row[3])]
        assert eos_ms == int(summ["n_eos"]), f"Table3E {arm_key} EOS count mismatch"
        assert cap_ms == int(summ["n_hit_max_new_tokens"]), f"Table3E {arm_key} capped count mismatch"

        # Strict pass@1
        sc_n, sc_tot, sc_pct, _ = _parse_pass1_cell(row[4])
        assert sc_tot == int(summ["n_total"]) == 128
        assert sc_n == int(summ["n_correct"]), f"Table3E {arm_key} strict n_correct mismatch"
        assert_close(sc_pct, float(summ["pass_at_1"]) * 100.0, 0.015, f"Table3E {arm_key} strict pass@1 %")

        # Post-hoc md_line sensitivity
        ml_n, ml_tot, ml_pct, ml_delta = _parse_pass1_cell(row[5])
        ml_js = md_line[arm_key]
        assert ml_tot == 128
        assert ml_n == int(ml_js["rescored_n_correct"]), f"Table3E {arm_key} md_line n_correct mismatch"
        assert_close(ml_pct, float(ml_js["rescored_pass_at_1"]) * 100.0, 0.015, f"Table3E {arm_key} md_line pass@1 %")
        if ml_delta is not None:
            assert ml_delta == int(ml_js["rescored_n_correct"]) - int(summ["n_correct"])
        else:
            assert int(ml_js["rescored_n_correct"]) == int(summ["n_correct"])

        # Post-hoc md_line+inline sensitivity
        mi_n, mi_tot, mi_pct, mi_delta = _parse_pass1_cell(row[6])
        mi_js = md_inline[arm_key]
        assert mi_tot == 128
        assert mi_n == int(mi_js["rescored_n_correct"]), f"Table3E {arm_key} md_line+inline n_correct mismatch"
        assert_close(mi_pct, float(mi_js["rescored_pass_at_1"]) * 100.0, 0.015, f"Table3E {arm_key} md_line+inline pass@1 %")
        if mi_delta is not None:
            assert mi_delta == int(mi_js["rescored_n_correct"]) - int(summ["n_correct"])
        else:
            assert int(mi_js["rescored_n_correct"]) == int(summ["n_correct"])

    assert set(seen_3e) == {"base", "zone1_top7.8", "zone2_all92.2", "non_mlp_only", "full_mlp_weight_swap", "rl_zero_math"}


# ---------------------------------------------------------------------------
# Test 9: Provenance manifest (9 SHA-256 artifacts, zero NaN/Inf) & Gate Disclosures
# ---------------------------------------------------------------------------
def test_registered_gate_failures_disclosed_and_provenance_manifest_valid() -> None:
    ms_text = read_text(MS_PATH)
    manifest = load_json("results/v5_2/v5_2_execution_provenance_manifest.json", strict_finite=True)
    _assert_all_finite(manifest)

    artifacts = manifest["v5_2_result_artifacts_sha256"]
    assert len(artifacts) == 9, f"Expected 9 V5.2 artifacts in manifest, got {len(artifacts)}"

    for name, meta in artifacts.items():
        fpath = REPO_ROOT / meta["path"]
        assert fpath.exists(), f"Manifest artifact missing on disk: {fpath}"
        assert fpath.stat().st_size == int(meta["bytes"]), (
            f"Byte-size mismatch for {name}: disk={fpath.stat().st_size} vs manifest={meta['bytes']}"
        )
        h = hashlib.sha256()
        with fpath.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        assert h.hexdigest() == meta["sha256"], (
            f"SHA-256 mismatch for {name}: disk={h.hexdigest()} vs manifest={meta['sha256']}"
        )

    # Programmatically collect every False boolean gate/pass field across all V5.1 JSONs
    v5_1_files = (
        "results/v5_1/v5_1_c1_single_layer_law1.json",
        "results/v5_1/v5_1_c2_clean_domain_and_gsm8k.json",
        "results/v5_1/v5_1_c3_olmo2_posttrain_replication.json",
        "results/v5_1/v5_1_c4_empirical_fisher.json",
    )

    failed_gates: list[tuple[str, str]] = []

    def _collect_false_gates(fname: str, obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                p = f"{path}.{k}" if path else k
                if isinstance(v, bool) and v is False and ("gate" in k.lower() or "pass" in k.lower()):
                    failed_gates.append((fname, p))
                _collect_false_gates(fname, v, p)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _collect_false_gates(fname, v, f"{path}[{i}]")

    for rel in v5_1_files:
        _collect_false_gates(Path(rel).name, load_json(rel))

    c2_pilot_fails = [p for f, p in failed_gates if f == "v5_1_c2_clean_domain_and_gsm8k.json" and p == "part_b_pilot_and_rl.pilot_gate_pass"]
    c2_parta_fails = [p for f, p in failed_gates if f == "v5_1_c2_clean_domain_and_gsm8k.json" and p.endswith(".gate_frac_pass")]
    c3_kurt_fails = [p for f, p in failed_gates if f == "v5_1_c3_olmo2_posttrain_replication.json" and p == "gates.pass_delocalized_kurtosis_lt_3"]

    assert len(c2_pilot_fails) == 1
    assert len(c2_parta_fails) == 12
    assert len(c3_kurt_fails) == 1
    # Ensure NO undisclosed/unaccounted False gate exists anywhere in V5.1 JSONs
    assert len(failed_gates) == len(c2_pilot_fails) + len(c2_parta_fails) + len(c3_kurt_fails), (
        f"Unaccounted failed registered gates detected: {failed_gates}"
    )

    # Extract Section 5.2 explicitly and verify every failed registered gate is disclosed with exact numbers
    sec52_m = re.search(
        r"### 5\.2 Registered Gate Failures and V5\.2 Plan Deviations(.*?)### 5\.3",
        ms_text,
        flags=re.DOTALL,
    )
    assert sec52_m is not None, "Section 5.2 not found in manuscript"
    sec52 = sec52_m.group(1)
    rows_52 = extract_markdown_table(sec52, "Experiment / Gate")
    sec52_rows_text = {clean_md(r[0]): " | ".join(clean_md(c) for c in r) for r in rows_52}

    # 1) v5_1_c2 pilot_gate_pass == False
    pilot_row = next((txt for k, txt in sec52_rows_text.items() if "C2 Part B Pilot Gate" in k), None)
    assert pilot_row is not None, "Missing Section 5.2 disclosure for V5.1 C2 pilot_gate_pass"
    assert "pilot_gate_pass" in pilot_row and "False" in pilot_row
    assert "0.5625" in pilot_row and "0.4375" in pilot_row

    # 2) v5_1_c2 Part A gate_frac_pass == False (12/12)
    frac_row = next((txt for k, txt in sec52_rows_text.items() if "C2 Part A Fraction Gate" in k), None)
    assert frac_row is not None, "Missing Section 5.2 disclosure for V5.1 C2 Part A gate_frac_pass"
    assert "False" in frac_row and "12/12" in frac_row and "0.002" in frac_row and "0.0035–0.0099" in frac_row

    # 3) v5_1_c3 pass_delocalized_kurtosis_lt_3 == False
    kurt_row = next((txt for k, txt in sec52_rows_text.items() if "C3 Delocalization Gate" in k), None)
    assert kurt_row is not None, "Missing Section 5.2 disclosure for V5.1 C3 pass_delocalized_kurtosis_lt_3"
    assert "False" in kurt_row and "9/12" in kurt_row and "32.97" in kurt_row and "9.54" in kurt_row


# ---------------------------------------------------------------------------
# Test 10: Key prose, footnote, and plot-legend assertions (guards against text drift)
# ---------------------------------------------------------------------------
def test_key_prose_footnotes_and_plot_legend_parity() -> None:
    ms_text = read_text(MS_PATH)
    plot_text = read_text(PLOT_PATH)
    e1 = load_json("results/v5_2/v5_2_e1_law1_hardened.json", strict_finite=True)
    e3b = load_json("results/v5_2/v5_2_e3_clean_exclusion_and_parity_bridge.json", strict_finite=True)
    e4 = load_json("results/v5_2/v5_2_e4_bf16_null_and_fp32_fisher.json", strict_finite=True)

    # 1. E1 exact-count round() & smallest-magnitude prefix EM description + prose CIs
    assert r"\operatorname{round}(q" in ms_text, "E1 count formula must use round(q*N), not floor"
    assert "build_energy_matched_mask" in ms_text and "smallest-magnitude prefix" in ms_text
    assert "0.961×–0.989×" in ms_text
    p160_fin = e1["models"]["pythia-160m"]["bootstrap"]["families"]["cond_mean"]["mean_rot_over_nat"]["by_checkpoint"]["step143000"]
    assert f"{p160_fin['point']:.2f}× [{p160_fin['ci_low']:.2f}, {p160_fin['ci_high']:.2f}]" in ms_text
    o3_cond_rom = e1["models"]["olmo3-7b"]["bootstrap"]["families"]["cond_mean"]["ratio_of_means"]["reselected_peak_over_final"]
    assert f"{o3_cond_rom['point']:.2f}× [{o3_cond_rom['ci_low']:.2f}, {o3_cond_rom['ci_high']:.2f}]" in ms_text
    o3_ec_rom = e1["models"]["olmo3-7b"]["bootstrap"]["families"]["energy_matched_cond_mean"]["ratio_of_means"]["reselected_peak_over_final"]
    assert f"{o3_ec_rom['point']:.2f}× [{o3_ec_rom['ci_low']:.2f}, {o3_ec_rom['ci_high']:.2f}]" in ms_text

    # 2. E2 arm1 (masked) vs arm1b (unmasked) identity & Table 2A fraction-drift range
    assert "`arm1` (`arm1_rightpad_masked`)" in ms_text
    assert "`arm1b` (`arm1b_rightpad_unmasked_calreal_scorereal_ref`)" in ms_text
    assert "0.0005–0.0287" in ms_text and "OLMoE-LW" in ms_text
    assert "`Pythia-410M` `0.0180 / 0.0210`" in ms_text
    assert "in the `top 1%` bin" in ms_text

    # 3. E3 headline +10.59 pp & scoped 8-reported McNemar + omitted post-hoc disclosures
    p1_diff = e3b["paired_comparisons"]["sym_excl__zone1__vs__sym_excl__zone2_postnorm_matched"]
    p1_str = (
        f"+{p1_diff['macro_closure_diff_a_minus_b']*100:.2f} pp "
        f"[+{p1_diff['macro_closure_diff_95ci'][0]*100:.2f}, +{p1_diff['macro_closure_diff_95ci'][1]*100:.2f}]"
    )
    assert p1_str in ms_text, f"Headline Policy 1 diff string {p1_str!r} missing from manuscript prose"
    assert "none of the 8 reported paired McNemar comparisons" in ms_text
    assert "7 omitted all-pairs contrasts (4 of them against length-censored `rl_zero_math`)" in ms_text
    assert "p = 0.031" in ms_text and "p = 0.013" in ms_text and "p = 0.021" in ms_text
    assert "8 reported McNemar pairs n.s." in plot_text

    # 4. E4 Model C observed-rank range, Model B per-layer ~12%, and Pi_loc definition
    obs_ratios = [
        float(e4["part1_c3_hardened"]["transitions"][tk]["model_c_lowrank_bf16_inflation"]["r_pr_obs"]["mean_rank_inflation_ratio"])
        for tk in ("olmo2:sft->dpo", "olmo2:dpo->rlvr", "olmo3:dpo->rlvr", "olmo3:base->rl_zero_math")
    ]
    assert f"{min(obs_ratios):.2f}×–{max(obs_ratios):.2f}×" in ms_text
    assert "within `~9.2%`" in ms_text and "per layer within `~12%`" in ms_text
    assert "mean update energy in the top-8% Fisher-ranked neurons divided by the mean update energy in the remaining 92%" in ms_text
    assert "per unit Fisher" not in ms_text

    # 5. Fig 1A legend accurately pairs layer dots with cond_mean (not zero)
    assert 'label="cond_mean (solid) + layer dots"' in plot_text
    assert 'label="zero (dashed)"' in plot_text
    assert 'label="zero (dashed) + layer dots"' not in plot_text
