"""Automated strict half-ULP parity, GFM table, figure, and provenance tests for V6 Papers A & B.

Pure-Python + numpy + pytest ONLY (zero scipy dependency).
Enforces mechanical parity across:
  - Paper A: studies/clean_neuron_evolution/PAPER_A_POSTTRAINING_GEOMETRY_AND_TRANSPLANTS.md
      * All main tables (Table 1, Table 2, Table 3)
      * Key appendix tables (A2.1, A2.2, A2.3, A3.1, A3.2, A3.3, A4.1)
      * Headline prose claims, CIs, McNemar/Holm p-values, write-match gates, and disclosures
      * All 4 figures (paper_a_fig1..4.{png,pdf}) and GFM table integrity
      * Zero affirmative banned overclaims
  - V5.2 pointer header in V5_LAWS_OF_NEURON_EVOLUTION.md
  - Paper B: studies/clean_neuron_evolution/PAPER_B_NEURON_ABLATION_MEASUREMENT_VALIDITY.md
      * Cleanly skipped ONLY while Paper B / v6_exp4_e1_intervention_identification.json are pending,
        and auto-activated the moment those artifacts land.
  - V6 execution provenance manifest (v6_execution_provenance_manifest.json):
      * Present artifacts checked immediately; full complete==True check auto-activates once complete.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
FIG_DIR = ROOT / "figures"

PAPER_A = ROOT / "PAPER_A_POSTTRAINING_GEOMETRY_AND_TRANSPLANTS.md"
PAPER_B = ROOT / "PAPER_B_NEURON_ABLATION_MEASUREMENT_VALIDITY.md"
V5_MS = ROOT / "V5_LAWS_OF_NEURON_EVOLUTION.md"

EXP1_JSON = ROOT / "results" / "v6" / "v6_exp1_e3_dose_and_controls.json"
EXP2_JSON = ROOT / "results" / "v6" / "v6_exp2_olmo2_replication_and_capability.json"
EXP2_AUDIT_JSON = ROOT / "results" / "v6" / "v6_exp2_stage2a_format_audit.json"
EXP3_JSON = ROOT / "results" / "v6" / "v6_exp3_directional_curvature_and_fisher.json"
EXP4_JSON = ROOT / "results" / "v6" / "v6_exp4_e1_intervention_identification.json"
MANIFEST_JSON = ROOT / "results" / "v6" / "v6_execution_provenance_manifest.json"


# ---------------------------------------------------------------------------
# Cached I/O, half-ULP assertions, and strict GFM table parsing helpers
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


def _manifest_is_complete() -> bool:
    if not MANIFEST_JSON.exists():
        return False
    try:
        return bool(json.loads(MANIFEST_JSON.read_text(encoding="utf-8")).get("complete", False))
    except Exception:
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_md(cell: str) -> str:
    s = cell.replace("**", "").replace("`", "").replace("\\*", "")
    s = re.sub(r"[*†‡]+", "", s)
    return s.strip()


def _strip_numeric_token(token: str) -> str:
    s = clean_md(token).replace(",", "").strip()
    s = re.sub(r"\s*(?:pp|mrad)$", "", s).strip()
    s = re.sub(r"[×x%°]$", "", s).strip()
    return s


def parse_num(token: str) -> float:
    return float(_strip_numeric_token(token))


def inferred_half_ulp(token: str) -> float:
    """Infer strict half-ULP tolerance directly from the printed decimal/scientific string."""
    s = _strip_numeric_token(token)
    m = re.match(r"^[+-]?(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?$", s)
    assert m is not None, f"Cannot infer precision from numeric token {token!r} (stripped={s!r})"
    dec = m.group(2)
    exp = int(m.group(3)) if m.group(3) is not None else 0
    dec_places = len(dec) if dec is not None else 0
    # Strict half-ULP = 0.5 * 10^(exp - dec_places) plus strictly relative float epsilon (never floored at 1.0!)
    step = 10.0 ** (exp - dec_places)
    return 0.5 * step + 1e-12 * abs(float(s))


def assert_half_ulp_token(token: str, json_val: float, label: str, extra_tol: float = 0.0) -> None:
    """Check that a printed numeric token matches json_val within strict half-ULP of its displayed digits."""
    ms_val = parse_num(token)
    tol = inferred_half_ulp(token) + extra_tol
    diff = abs(ms_val - json_val)
    assert diff <= tol, (
        f"Half-ULP mismatch for {label}: printed={token!r} ({ms_val}) vs json={json_val:.12g} "
        f"(|diff|={diff:.6g} > half_ulp={tol:.6g})"
    )


def assert_half_ulp(ms_val: float, json_val: float, decimals: int, label: str, extra_tol: float = 0.0) -> None:
    """Check ms_val against json_val within strict half-ULP for a known decimal precision."""
    tol = 0.5 * (10.0 ** (-decimals)) + 1e-12 * abs(json_val) + extra_tol
    diff = abs(ms_val - json_val)
    assert diff <= tol, (
        f"Half-ULP mismatch for {label}: ms={ms_val} vs json={json_val:.12g} "
        f"(|diff|={diff:.6g} > half_ulp={tol:.6g} for decimals={decimals})"
    )


def parse_slash_tokens(cell: str, expected_n: int = 2) -> tuple[str, ...]:
    parts = [p.strip() for p in clean_md(cell).split("/")]
    assert len(parts) == expected_n, f"Expected {expected_n} slash-separated tokens in {cell!r}, got {parts}"
    return tuple(parts)


def parse_val_and_ci_tokens(cell: str) -> tuple[str, str, str]:
    s = clean_md(cell)
    m = re.match(
        r"^([+-]?[\d,]+(?:\.\d+)?(?:[eE][+-]?\d+)?)[×%]?(?:\s*pp)?\s*"
        r"\[\s*([+-]?[\d,]+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*([+-]?[\d,]+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\]$",
        s,
    )
    assert m is not None, f"Could not parse 'val [lo, hi]' from {cell!r}"
    return m.group(1), m.group(2), m.group(3)


def validate_all_gfm_tables(text: str, min_tables: int, doc_label: str) -> int:
    """Verify every GFM table in text has matching header/separator/row column counts and zero broken pipes."""
    lines = text.splitlines()
    n_tables = 0
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-:| ]+\|$", lines[i + 1].strip()):
            n_tables += 1
            assert line.endswith("|"), f"{doc_label} Table #{n_tables} line {i + 1}: header missing trailing pipe: {line!r}"
            hdr_cols = len(line.strip("|").split("|"))
            sep_cols = len(lines[i + 1].strip().strip("|").split("|"))
            assert hdr_cols == sep_cols, (
                f"{doc_label} Table #{n_tables} line {i + 1}: hdr_cols={hdr_cols} != sep_cols={sep_cols}"
            )
            j = i + 2
            n_rows = 0
            while j < len(lines) and lines[j].strip().startswith("|"):
                rline = lines[j].strip()
                assert rline.endswith("|"), (
                    f"{doc_label} Table #{n_tables} line {j + 1}: row missing trailing pipe: {rline!r}"
                )
                row_cols = len(rline.strip("|").split("|"))
                assert row_cols == sep_cols, (
                    f"{doc_label} Table #{n_tables} line {j + 1}: row_cols={row_cols} != sep_cols={sep_cols}: {rline!r}"
                )
                n_rows += 1
                j += 1
            assert n_rows >= 1, f"{doc_label} Table #{n_tables} line {i + 1}: empty table body"
            i = j
        else:
            # Catch orphan table-like lines that start with '|' without a valid separator (ignoring code blocks)
            if line.startswith("|") and not line.startswith("|---"):
                # Allow pipe lines only inside fenced code blocks or math display lines
                if not re.match(r"^\|[^|]*\|$", line):
                    raise AssertionError(f"{doc_label} line {i + 1}: broken/orphan markdown pipe row: {line!r}")
            i += 1
    assert n_tables >= min_tables, f"{doc_label}: expected >= {min_tables} GFM tables, found {n_tables}"
    return n_tables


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
                f"Malformed GFM table header at line {i + 1}: hdr_cols={hdr_cols} != sep_cols={sep_cols}"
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


def assert_no_affirmative_overclaim(
    text: str,
    pattern: str,
    negation_window_re: str | None,
    doc_label: str,
) -> None:
    """Forbid pattern unconditionally (if negation_window_re is None) or unless explicitly negated locally."""
    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
        if negation_window_re is None:
            ctx = text[max(0, m.start() - 50):min(len(text), m.end() + 50)]
            raise AssertionError(f"Banned overclaim {pattern!r} found in {doc_label}: ...{ctx!r}...")
        win = text[max(0, m.start() - 55):min(len(text), m.end() + 45)]
        if not re.search(negation_window_re, win, flags=re.IGNORECASE):
            raise AssertionError(
                f"Unnegated banned overclaim {pattern!r} found in {doc_label}: ...{win!r}..."
            )


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    """Pure-Python Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(ordered):
        adj = min(1.0, (m - idx) * p)
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


# ===========================================================================
# PAPER A TESTS (ALL RUN NOW — ZERO SKIPS!)
# ===========================================================================
def test_paper_a_all_gfm_tables_valid() -> None:
    text = read_text(PAPER_A)
    n_tables = validate_all_gfm_tables(text, min_tables=11, doc_label="Paper A")
    assert n_tables == 11, f"Expected 11 GFM tables in Paper A, found {n_tables}"


def test_paper_a_figures_exist_and_referenced() -> None:
    text = read_text(PAPER_A)
    assert "file:///" not in text, "Paper A must not contain absolute file:/// links"

    expected_stems = [f"paper_a_fig{i}" for i in range(1, 5)]
    for stem in expected_stems:
        for ext in (".png", ".pdf"):
            p = FIG_DIR / f"{stem}{ext}"
            assert p.exists() and p.stat().st_size > 0, f"Paper A figure missing or empty: {p}"
        assert f"figures/{stem}.png" in text, f"Paper A missing inline image reference to figures/{stem}.png"

    # Verify every relative figures/ link in Paper A resolves to a non-empty file
    fig_links = re.findall(r"\[[^\]]*\]\((figures/[^)]+)\)", text)
    assert len(fig_links) >= 4
    for rel in fig_links:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Broken figure link in Paper A: {rel}"


def test_paper_a_no_banned_overclaims() -> None:
    text = read_text(PAPER_A)

    # Strictly forbidden anywhere in Paper A (including Gate 3 P0 regression guards!)
    strict_banned = (
        r"\bH200\b",
        r"survives all controls",
        r"Capability Dissociation",
        r"Reverses on held-out",
        r"all locked gates passed unchanged",
        r"fractions of a milliradian",
        r"reduces the ratio only by",
        r"requires the broad, distributed MLP update",
        r"resists single-zone localization",
        r"privilege is real in KL",
        r"5\.01[e×]10\^\{?-13\}?|5\.01e-13",
    )
    for pat in strict_banned:
        assert_no_affirmative_overclaim(text, pat, None, "Paper A")

    # Plotting script Gate 3 guards
    plot_a_src = read_text(ROOT / "v6_physics" / "plot_paper_a.py")
    assert "Equal Post-RMSNorm Write" not in plot_a_src, "plot_paper_a.py must not claim unmeasured Equal Post-RMSNorm Write on GSM8K"
    assert "Metal generation audit" not in plot_a_src, "plot_paper_a.py must not contain stray word 'Metal'"
    assert "Exploratory" in plot_a_src and "FAILED" in plot_a_src, "plot_paper_a.py Fig 3 must label rotated basis exploratory & 2-scale failed"

    # Permitted ONLY when explicitly negated/retired in scope disclosures
    assert_no_affirmative_overclaim(
        text,
        r"independent model families",
        r"\b(?:not|rather than)\s+independent model families\b",
        "Paper A",
    )
    assert_no_affirmative_overclaim(
        text,
        r"Model C[^\n.]{0,80}upper bound",
        r"(?:\*\*no\*\*\s+claim|no\s+claim|\(retired|retired)",
        "Paper A",
    )


def test_v5_manuscript_has_v6_two_paper_pointer_header() -> None:
    top_lines = "\n".join(read_text(V5_MS).splitlines()[:15])
    assert "PAPER_A_POSTTRAINING_GEOMETRY_AND_TRANSPLANTS.md" in top_lines, (
        "V5_LAWS_OF_NEURON_EVOLUTION.md top header must reference PAPER_A_POSTTRAINING_GEOMETRY_AND_TRANSPLANTS.md"
    )
    assert "PAPER_B_NEURON_ABLATION_MEASUREMENT_VALIDITY.md" in top_lines, (
        "V5_LAWS_OF_NEURON_EVOLUTION.md top header must reference PAPER_B_NEURON_ABLATION_MEASUREMENT_VALIDITY.md"
    )


def test_paper_a_table1_and_appendix_a2_3_a4_1_weight_geometry_parity() -> None:
    text = read_text(PAPER_A)
    e3 = load_json("results/v6/v6_exp3_directional_curvature_and_fisher.json", strict_finite=True)
    e4 = load_json("results/v5_2/v5_2_e4_bf16_null_and_fp32_fisher.json", strict_finite=True)

    s3_trans = e3["stage3_spectral_and_subspace"]["transitions"]
    e4_trans = e4["part1_c3_hardened"]["transitions"]

    t1_key_map = [
        ("OLMo-3 Base→SFT", "olmo3:base->sft", False),
        ("OLMo-3 Base→RL-Zero", "olmo3:base->rl_zero_math", True),
        ("OLMo-3 SFT→DPO", "olmo3:sft->dpo", True),
        ("OLMo-3 DPO→RLVR", "olmo3:dpo->rlvr", True),
        ("OLMo-2 Base→SFT", "olmo2:base->sft", False),
        ("OLMo-2 SFT→DPO", "olmo2:sft->dpo", True),
        ("OLMo-2 DPO→RLVR", "olmo2:dpo->rlvr", True),
    ]

    # --- Table 1 (all 7 transitions: geodesic mrad, PR, EntRank, W0 left/right/both at k=16) ---
    rows_t1 = extract_markdown_table(text, "`PR`: Obs / `B` / `D`")
    assert len(rows_t1) == 7

    for row, (prefix, tkey, has_model_d) in zip(rows_t1, t1_key_map):
        lbl = clean_md(row[0])
        assert lbl.startswith(prefix), f"Table 1 row mismatch: got {lbl!r}, expected {prefix!r}"

        # Geodesic mrad from V5.2-E4
        geo_mrad_js = float(e4_trans[tkey]["summary_across_layers"]["d_ang_geodesic_mean"]) * 1000.0
        assert_half_ulp_token(row[1], geo_mrad_js, f"Table1 {tkey} d_ang_geo_mrad")

        ps = s3_trans[tkey]["probe_layers_summary"]
        pr_obs, pr_b, pr_d = parse_slash_tokens(row[2], 3)
        assert_half_ulp_token(pr_obs, float(ps["obs_mean_pr"]), f"Table1 {tkey} PR obs")
        assert_half_ulp_token(pr_b, float(ps["model_B_mean_pr"]), f"Table1 {tkey} PR Model B")
        if has_model_d:
            assert_half_ulp_token(pr_d, float(ps["model_D_mean_pr"]), f"Table1 {tkey} PR Model D")
        else:
            assert pr_d == "—"

        er_obs, er_b, er_d = parse_slash_tokens(row[3], 3)
        assert_half_ulp_token(er_obs, float(ps["obs_mean_ent_rank"]), f"Table1 {tkey} EntRank obs")
        assert_half_ulp_token(er_b, float(ps["model_B_mean_ent_rank"]), f"Table1 {tkey} EntRank Model B")
        if has_model_d:
            assert_half_ulp_token(er_d, float(ps["model_D_mean_ent_rank"]), f"Table1 {tkey} EntRank Model D")
        else:
            assert er_d == "—"

        w0_k16 = s3_trans[tkey]["w0_subspace_overlap_macro"]["k16"]
        for col_idx, side in ((4, "left"), (5, "right"), (6, "both")):
            o_tok, b_tok, d_tok = parse_slash_tokens(row[col_idx], 3)
            assert_half_ulp_token(o_tok, float(w0_k16[side]["observed"]), f"Table1 {tkey} W0 {side} k16 obs")
            assert_half_ulp_token(b_tok, float(w0_k16[side]["model_B"]), f"Table1 {tkey} W0 {side} k16 Model B")
            if has_model_d:
                assert_half_ulp_token(d_tok, float(w0_k16[side]["model_D"]), f"Table1 {tkey} W0 {side} k16 Model D")
            else:
                assert d_tok == "—"
            # Verify observed > Model A and > Model B at k=16 for every transition & side
            assert float(w0_k16[side]["observed"]) > float(w0_k16[side]["model_A"])
            assert float(w0_k16[side]["observed"]) > float(w0_k16[side]["model_B"])

    # Verify Table 1 footnote Model A continuous & BF16 ranges
    o2_sft_ps = s3_trans["olmo2:base->sft"]["probe_layers_summary"]
    assert_half_ulp(2985.0, float(o2_sft_ps["model_A_mean_pr"]), 1, "Table1 fn OLMo-2 Base->SFT PR_A")
    assert_half_ulp(3400.5, float(o2_sft_ps["model_A_mean_ent_rank"]), 1, "Table1 fn OLMo-2 Base->SFT EntRank_A")
    bf16_keys = [k for _, k, _ in t1_key_map if k != "olmo2:base->sft"]
    pr_a_vals = [float(s3_trans[k]["probe_layers_summary"]["model_A_mean_pr"]) for k in bf16_keys]
    er_a_vals = [float(s3_trans[k]["probe_layers_summary"]["model_A_mean_ent_rank"]) for k in bf16_keys]
    assert_half_ulp(2978.2, min(pr_a_vals), 1, "Table1 fn BF16 PR_A min")
    assert_half_ulp(2984.9, max(pr_a_vals), 1, "Table1 fn BF16 PR_A max")
    assert_half_ulp(3395.9, min(er_a_vals), 1, "Table1 fn BF16 EntRank_A min")
    assert_half_ulp(3400.4, max(er_a_vals), 1, "Table1 fn BF16 EntRank_A max")

    # --- Table A2.3 (complete W0 overlap sweep k in {16, 64, 256, 1024} on both primary RL transitions) ---
    rows_a23 = extract_markdown_table(text, "Transition & Side")
    assert len(rows_a23) == 6
    a23_spec = [
        ("olmo3:base->rl_zero_math", "left"),
        ("olmo3:base->rl_zero_math", "right"),
        ("olmo3:base->rl_zero_math", "both"),
        ("olmo2:dpo->rlvr", "left"),
        ("olmo2:dpo->rlvr", "right"),
        ("olmo2:dpo->rlvr", "both"),
    ]
    for row, (tkey, side) in zip(rows_a23, a23_spec):
        assert side in clean_md(row[0]), f"Table A2.3 row mismatch: expected {side!r} in {row[0]!r}"
        w0 = s3_trans[tkey]["w0_subspace_overlap_macro"]
        for col_idx, k_key in ((1, "k16"), (2, "k64"), (3, "k256"), (4, "k1024")):
            o_tok, b_tok, d_tok = parse_slash_tokens(row[col_idx], 3)
            cell_js = w0[k_key][side]
            assert_half_ulp_token(o_tok, float(cell_js["observed"]), f"TableA2.3 {tkey} {side} {k_key} obs")
            assert_half_ulp_token(b_tok, float(cell_js["model_B"]), f"TableA2.3 {tkey} {side} {k_key} Model B")
            assert_half_ulp_token(d_tok, float(cell_js["model_D"]), f"TableA2.3 {tkey} {side} {k_key} Model D")
            assert float(cell_js["observed"]) > float(cell_js["model_A"])
            assert float(cell_js["observed"]) > float(cell_js["model_B"])

    # --- Table A4.1 (V5.2-E4 Part 1 bf16 ULP forensics across all 6 BF16->BF16 transitions) ---
    rows_a41 = extract_markdown_table(text, "`1-ULP` Share of Changed")
    assert len(rows_a41) == 6
    a41_map = {
        "OLMo-2 SFT→DPO": "olmo2:sft->dpo",
        "OLMo-2 DPO→RLVR": "olmo2:dpo->rlvr",
        "OLMo-3 Base→SFT": "olmo3:base->sft",
        "OLMo-3 SFT→DPO": "olmo3:sft->dpo",
        "OLMo-3 DPO→RLVR": "olmo3:dpo->rlvr",
        "OLMo-3 Base→RL-Zero": "olmo3:base->rl_zero_math",
    }
    for row in rows_a41:
        lbl = clean_md(row[0])
        assert lbl in a41_map, f"Unexpected Table A4.1 label: {lbl!r}"
        tkey = a41_map[lbl]
        td = e4_trans[tkey]
        fc_o, fc_a = parse_slash_tokens(row[1], 2)
        assert_half_ulp_token(fc_o, float(td["bf16_ulp_forensics_overall"]["frac_changed"]), f"TableA4.1 {tkey} frac_changed obs")
        assert_half_ulp_token(fc_a, float(td["model_a_global_bf16_null"]["frac_changed"]["mean"]), f"TableA4.1 {tkey} frac_changed A")

        one_ulp_share = float(td["bf16_ulp_forensics_overall"]["frac_1_ulp_among_changed"]) * 100.0
        assert_half_ulp_token(row[2], one_ulp_share, f"TableA4.1 {tkey} 1-ULP share %")

        sp_o, sp_a = parse_slash_tokens(row[3], 2)
        assert_half_ulp_token(sp_o, float(td["summary_across_layers"]["obs_param_spearman_abs_w_vs_dw2_mean"]), f"TableA4.1 {tkey} sp obs")
        assert_half_ulp_token(sp_a, float(td["model_a_global_bf16_null"]["param_spearman_abs_w_vs_dw2"]["mean"]), f"TableA4.1 {tkey} sp A")

        rm = re.match(r"^([\d.]+)\s*/\s*([\d.]+)\s*\(([\d.]+)×\)$", clean_md(row[4]))
        assert rm is not None, f"Could not parse Table A4.1 R_obs/B cell: {row[4]!r}"
        assert_half_ulp_token(rm.group(1), float(td["summary_across_layers"]["R_ang_rad_obs_ratio_of_medians"]), f"TableA4.1 {tkey} R_obs")
        assert_half_ulp_token(rm.group(2), float(td["model_b_per_neuron_bf16_null"]["R_ang_rad_ratio_of_medians"]["mean"]), f"TableA4.1 {tkey} R_B")
        assert_half_ulp_token(rm.group(3), float(td["model_b_per_neuron_bf16_null"]["R_obs_over_R_model_b_ratio_of_medians"]["mean"]), f"TableA4.1 {tkey} Obs/B")

        assert_half_ulp_token(row[5], float(td["model_c_lowrank_bf16_inflation"]["r16"]["mean_rank_inflation_ratio"]), f"TableA4.1 {tkey} Model C r16")


def test_paper_a_table2_and_appendix_a2_1_directional_curvature_parity() -> None:
    text = read_text(PAPER_A)
    e3 = load_json("results/v6/v6_exp3_directional_curvature_and_fisher.json", strict_finite=True)
    s1 = e3["stage1_directional_curvature"]
    s1_trans = s1["transitions"]

    t2_order = [
        ("OLMo-3 Base→RL-Zero", "olmo3:base->rl_zero_math"),
        ("OLMo-3 Base→SFT", "olmo3:base->sft"),
        ("OLMo-3 SFT→DPO", "olmo3:sft->dpo"),
        ("OLMo-3 DPO→RLVR", "olmo3:dpo->rlvr"),
        ("OLMo-2 Base→SFT", "olmo2:base->sft"),
        ("OLMo-2 SFT→DPO", "olmo2:sft->dpo"),
        ("OLMo-2 DPO→RLVR", "olmo2:dpo->rlvr"),
    ]

    # --- Table 2 (all 7 transitions) ---
    rows_t2 = extract_markdown_table(text, "`pre_gen` $R_{\\text{off}}$ `[95% CI]`")
    assert len(rows_t2) == 7

    for row, (prefix, tkey) in zip(rows_t2, t2_order):
        lbl = clean_md(row[0])
        assert lbl.startswith(prefix), f"Table 2 row mismatch: got {lbl!r}, expected {prefix!r}"
        td = s1_trans[tkey]

        assert_half_ulp_token(row[1], float(td["delta_mlp_frob_norm"]), f"Table2 {tkey} delta_mlp_frob_norm")

        pre_c = td["corpora"]["pre_gen"]
        sec = pre_c["secant_finite_step"]["M1"]
        assert_half_ulp_token(row[2], float(sec["KL_fwd_tok_weighted"]), f"Table2 {tkey} KL_fin")

        kappa_jvp_pre = float(pre_c["ratios_and_telescoping"]["M1"]["ratios"]["R_C1_rademacher"]["tok_weighted"]["num_mean"])
        kappa_fin_over_jvp = float(sec["kappa_finite_tok_weighted"]) / kappa_jvp_pre
        assert_half_ulp_token(row[3], kappa_fin_over_jvp, f"Table2 {tkey} kappa_fin/kappa_JVP")

        for col_idx, cname in ((4, "pre_gen"), (5, "human_gold"), (6, "wikitext_matched")):
            pt_tok, lo_tok, hi_tok = parse_val_and_ci_tokens(row[col_idx])
            tw = td["corpora"][cname]["ratios_and_telescoping"]["M1"]["ratios"]["R_C1_rademacher"]["tok_weighted"]
            assert_half_ulp_token(pt_tok, float(tw["point"]), f"Table2 {tkey} {cname} R_off point")
            assert_half_ulp_token(lo_tok, float(tw["ci95"][0]), f"Table2 {tkey} {cname} R_off lo")
            assert_half_ulp_token(hi_tok, float(tw["ci95"][1]), f"Table2 {tkey} {cname} R_off hi")

        # Domain selectivity R_off(pre_gen/wiki) / Raw kappa(pre_gen/wiki)
        sel_tok, raw_tok = parse_slash_tokens(row[7], 2)
        ds_pt = float(td["domain_selectivity"]["M1"]["pre_gen_over_wiki"]["tok_weighted"]["point"])
        kappa_wiki = float(td["corpora"]["wikitext_matched"]["ratios_and_telescoping"]["M1"]["ratios"]["R_C1_rademacher"]["tok_weighted"]["num_mean"])
        raw_ratio = kappa_jvp_pre / kappa_wiki
        assert_half_ulp_token(sel_tok, ds_pt, f"Table2 {tkey} pre_gen/wiki R_off selectivity")
        assert_half_ulp_token(raw_tok, raw_ratio, f"Table2 {tkey} pre_gen/wiki raw kappa ratio")

    # Verify explicit raw math/wiki headline ratios from prompt (123.1x, 4.56x, 0.22x, 0.88x)
    def _raw_math_over_wiki(tkey: str) -> float:
        td = s1_trans[tkey]
        kp = float(td["corpora"]["pre_gen"]["ratios_and_telescoping"]["M1"]["ratios"]["R_C1_rademacher"]["tok_weighted"]["num_mean"])
        kw = float(td["corpora"]["wikitext_matched"]["ratios_and_telescoping"]["M1"]["ratios"]["R_C1_rademacher"]["tok_weighted"]["num_mean"])
        return kp / kw

    assert_half_ulp(123.1, _raw_math_over_wiki("olmo3:base->rl_zero_math"), 1, "Raw math/wiki OLMo-3 RL-Zero")
    assert_half_ulp(4.56, _raw_math_over_wiki("olmo2:dpo->rlvr"), 2, "Raw math/wiki OLMo-2 RLVR")
    assert_half_ulp(0.22, _raw_math_over_wiki("olmo3:base->sft"), 2, "Raw math/wiki OLMo-3 SFT")
    assert_half_ulp(0.88, _raw_math_over_wiki("olmo3:dpo->rlvr"), 2, "Raw math/wiki OLMo-3 DPO->RLVR")

    # --- Table A2.1 (all 7 transitions: 5-factor telescoping, R_B, R_C2, post_gen R_off, R_model_D) ---
    rows_a21 = extract_markdown_table(text, "Product (`Real/A_glob`)")
    assert len(rows_a21) == 7

    for row, (prefix, tkey) in zip(rows_a21, t2_order):
        assert clean_md(row[0]).startswith(prefix), f"Table A2.1 row mismatch: {row[0]!r}"
        td = s1_trans[tkey]
        rt = td["corpora"]["pre_gen"]["ratios_and_telescoping"]["M1"]
        tel = rt["telescoping"]
        ratios = rt["ratios"]

        assert abs(float(tel["telescoping_rel_err"])) < 1e-12, f"Nonzero telescoping_rel_err on {tkey}"
        assert_half_ulp_token(row[1], float(tel["f1_layer_mat_alloc"]), f"TableA2.1 {tkey} f1")
        assert_half_ulp_token(row[2], float(tel["f2_bf16_rounding_A"]), f"TableA2.1 {tkey} f2")
        assert_half_ulp_token(row[3], float(tel["f3_neuron_norm_B"]), f"TableA2.1 {tkey} f3")
        assert_half_ulp_token(row[4], float(tel["f4_entry_sparsity_C1"]), f"TableA2.1 {tkey} f4")
        assert_half_ulp_token(row[5], float(tel["f5_offdiag_alignment_R_off"]), f"TableA2.1 {tkey} f5")
        assert_half_ulp_token(row[6], float(tel["telescoping_product"]), f"TableA2.1 {tkey} product")
        assert_half_ulp_token(row[7], float(ratios["R_B_bf16"]["tok_weighted"]["point"]), f"TableA2.1 {tkey} R_B")
        assert_half_ulp_token(row[8], float(ratios["R_C2_neuron_perm"]["tok_weighted"]["point"]), f"TableA2.1 {tkey} R_C2")

        post_r_off = float(td["corpora"]["post_gen"]["ratios_and_telescoping"]["M1"]["ratios"]["R_C1_rademacher"]["tok_weighted"]["point"])
        assert_half_ulp_token(row[9], post_r_off, f"TableA2.1 {tkey} post_gen R_off")

        rmd_cell = clean_md(row[10])
        rmd_head = re.sub(r"\(.*\)$", "", rmd_cell).strip()
        assert_half_ulp_token(rmd_head, float(ratios["R_model_D"]["tok_weighted"]["point"]), f"TableA2.1 {tkey} R_model_D")
        m_rd = re.search(r"R_off\^D=([\d.]+)", rmd_cell)
        if m_rd is not None:
            assert_half_ulp_token(m_rd.group(1), float(ratios["r_off_model_d"]["tok_weighted"]["point"]), f"TableA2.1 {tkey} R_off^D")

    # --- Shared-anchor RL/SFT contrasts (1,870x / 527x) and RL/Model D (2,738x) ---
    c_rl_sft = s1["trained_update_contrasts"]["olmo3_R_off_RL_over_SFT_M1"]
    pre_ct = c_rl_sft["pre_gen"]["tok_weighted"]
    gold_ct = c_rl_sft["human_gold"]["tok_weighted"]
    assert_half_ulp(1870.0, float(pre_ct["point"]), 0, "RL/SFT pre_gen point")
    assert_half_ulp(1635.0, float(pre_ct["ci95"][0]), 0, "RL/SFT pre_gen CI lo")
    assert_half_ulp(2144.0, float(pre_ct["ci95"][1]), 0, "RL/SFT pre_gen CI hi")
    assert_half_ulp(527.0, float(gold_ct["point"]), 0, "RL/SFT human_gold point")
    assert_half_ulp(446.0, float(gold_ct["ci95"][0]), 0, "RL/SFT human_gold CI lo")
    assert_half_ulp(616.0, float(gold_ct["ci95"][1]), 0, "RL/SFT human_gold CI hi")
    assert "1,870×" in text and "527×" in text

    rl_over_d = s1_trans["olmo3:base->rl_zero_math"]["corpora"]["pre_gen"]["ratios_and_telescoping"]["M1"]["ratios"]["r_off_rl_over_model_d"]["tok_weighted"]
    assert_half_ulp(2738.0, float(rl_over_d["point"]), 0, "RL/Model D point")
    assert_half_ulp(2378.0, float(rl_over_d["ci95"][0]), 0, "RL/Model D CI lo")
    assert_half_ulp(3122.0, float(rl_over_d["ci95"][1]), 0, "RL/Model D CI hi")

    # --- stage1b_coherence (rho_layer and mean probe-layer rho_proj) ---
    coh_expected = [
        ("olmo3:base->rl_zero_math", 15.88, 3.33, 2.90, 1.67),
        ("olmo3:base->sft", 2.08, 2.02, 1.45, 1.25),
        ("olmo2:dpo->rlvr", 11.03, 4.80, 2.32, 1.66),
    ]
    for tkey, rl_pre, rl_wiki, rp_pre, rp_wiki in coh_expected:
        coh = s1_trans[tkey]["stage1b_coherence"]
        assert_half_ulp(rl_pre, float(coh["pre_gen"]["M1"]["rho_layer"]), 2, f"{tkey} rho_layer pre_gen")
        assert_half_ulp(rl_wiki, float(coh["wikitext_matched"]["M1"]["rho_layer"]), 2, f"{tkey} rho_layer wiki")
        mean_rp_pre = float(np.mean([v["rho_proj"] for v in coh["pre_gen"]["M1"]["rho_proj_by_layer"].values()]))
        mean_rp_wiki = float(np.mean([v["rho_proj"] for v in coh["wikitext_matched"]["M1"]["rho_proj_by_layer"].values()]))
        assert_half_ulp(rp_pre, mean_rp_pre, 2, f"{tkey} mean rho_proj pre_gen")
        assert_half_ulp(rp_wiki, mean_rp_wiki, 2, f"{tkey} mean rho_proj wiki")

    # --- T=1.0 stochastic rollout check ---
    t1_pre = s1_trans["olmo3:base->rl_zero_math"]["corpora"]["pre_gen_sampled_t1"]["ratios_and_telescoping"]["M1"]["ratios"]["R_C1_rademacher"]["tok_weighted"]
    t1_post = s1_trans["olmo3:base->rl_zero_math"]["corpora"]["post_gen_sampled_t1"]["ratios_and_telescoping"]["M1"]["ratios"]["R_C1_rademacher"]["tok_weighted"]
    assert_half_ulp(37955.0, float(t1_pre["point"]), 0, "T=1.0 pre_gen R_off")
    assert_half_ulp(41447.0, float(t1_post["point"]), 0, "T=1.0 post_gen R_off")


def test_paper_a_stage2_diagonal_fisher_table_a2_2_and_prose_parity() -> None:
    text = read_text(PAPER_A)
    e3 = load_json("results/v6/v6_exp3_directional_curvature_and_fisher.json", strict_finite=True)
    anchors = e3["stage2_diagonal_fisher"]["anchors"]

    # Verify exact 18/54 failing reliability cells count across all anchor x regime x corpus x estimator
    total_cells = 0
    failed_cells = 0
    for ak, ad in anchors.items():
        for rk, rd in ad["regimes"].items():
            shr = rd["analysis"]["split_half_reliability"]
            for ck, cd in shr.items():
                for ek, ed in cd.items():
                    total_cells += 1
                    if not bool(ed["validity_gate_passed"]):
                        failed_cells += 1
    assert total_cells == 54 and failed_cells == 18, f"Expected 18/54 failing r_SB cells, got {failed_cells}/{total_cells}"
    assert "18/54" in text

    # --- Parse Table A2.2 (all 9 rows) ---
    rows_a22 = extract_markdown_table(text, "`F_exact` `r_SB`")
    assert len(rows_a22) == 9

    def _parse_rsb_status(cell: str) -> tuple[str, bool]:
        m = re.match(r"^([\d.]+)\s*\((OK|FAIL)\)$", clean_md(cell))
        assert m is not None, f"Could not parse r_SB cell: {cell!r}"
        return m.group(1), (m.group(2) == "OK")

    def _parse_rho_and_null(cell: str) -> tuple[str, str]:
        m = re.match(r"^([+-]?[\d.]+)\s*\(\s*([+-]?[\d.]+)\s*\)$", clean_md(cell))
        assert m is not None, f"Could not parse 'rho (Model A)' cell: {cell!r}"
        return m.group(1), m.group(2)

    single_rows = [
        (0, "olmo3:base", "M1", "pre_gen", ["olmo3:base->rl_zero_math", "olmo3:base->sft"]),
        (1, "olmo3:base", "M1", "human_gold", ["olmo3:base->rl_zero_math", "olmo3:base->sft"]),
        (2, "olmo3:base", "M1", "wikitext_matched", ["olmo3:base->rl_zero_math", "olmo3:base->sft"]),
        (3, "olmo2:dpo", "M1", "pre_gen", ["olmo2:dpo->rlvr"]),
        (4, "olmo2:dpo", "M1", "human_gold", ["olmo2:dpo->rlvr"]),
        (5, "olmo2:dpo", "M1", "wikitext_matched", ["olmo2:dpo->rlvr"]),
        (7, "olmo2:base", "M1", "pre_gen", ["olmo2:base->sft"]),
        (8, "olmo2:base", "M1", "wikitext_matched", ["olmo2:base->sft"]),
    ]

    for ridx, akey, reg, cname, tkeys in single_rows:
        row = rows_a22[ridx]
        an = anchors[akey]["regimes"][reg]["analysis"]
        shr = an["split_half_reliability"][cname]

        for col_idx, ek in ((1, "F_exact_tok"), (2, "F_true_sampled_tok"), (3, "F_pos_local_diag")):
            tok, is_ok = _parse_rsb_status(row[col_idx])
            assert_half_ulp_token(tok, float(shr[ek]["SB_of_mean_layer_r_half"]), f"TableA2.2 {akey} {cname} {ek} r_SB")
            assert is_ok is bool(shr[ek]["validity_gate_passed"]), f"TableA2.2 {akey} {cname} {ek} OK/FAIL mismatch"

        if len(tkeys) == 2:
            raw_toks = parse_slash_tokens(row[5], 2)
            part_parts = [p.strip() for p in clean_md(row[6]).split("/")]
            assert len(part_parts) == 2
            dom_toks = None if clean_md(row[7]) == "—" else parse_slash_tokens(row[7], 2)
        else:
            raw_toks = (clean_md(row[5]),)
            part_parts = [clean_md(row[6])]
            dom_toks = None if clean_md(row[7]) == "—" else (clean_md(row[7]),)

        for idx, tkey in enumerate(tkeys):
            fe = an["transitions"][tkey]["F_exact_tok"]
            pc = fe["per_corpus"][cname]
            assert_half_ulp_token(raw_toks[idx], float(pc["obs_macro_raw_spearman"]), f"TableA2.2 {tkey} {cname} raw rho")
            obs_p, ma_p = _parse_rho_and_null(part_parts[idx])
            assert_half_ulp_token(obs_p, float(pc["obs_macro_partial_given_W"]), f"TableA2.2 {tkey} {cname} partial|W")
            assert_half_ulp_token(ma_p, float(pc["model_a_macro_partial_given_W"]["mean"]), f"TableA2.2 {tkey} {cname} Model A partial|W")
            if dom_toks is not None:
                dc = fe["domain_specific_partial_spearman"][cname]
                assert_half_ulp_token(dom_toks[idx], float(dc["rho_math_given_wiki_and_W"]), f"TableA2.2 {tkey} {cname} partial|wiki,W")

    # Row 6: OLMo-2 DPO M2 (pre/post/wiki)
    row_m2 = rows_a22[6]
    shr_m2 = anchors["olmo2:dpo"]["regimes"]["M2"]["analysis"]["split_half_reliability"]
    for col_idx, ek in ((1, "F_exact_tok"), (2, "F_true_sampled_tok"), (3, "F_pos_local_diag")):
        toks = parse_slash_tokens(row_m2[col_idx], 3)
        for c_i, cname in enumerate(("pre_gen", "post_gen", "wikitext_matched")):
            assert_half_ulp_token(toks[c_i], float(shr_m2[cname][ek]["SB_of_mean_layer_r_half"]), f"TableA2.2 M2 {cname} {ek}")
            if ek != "F_pos_local_diag":
                assert shr_m2[cname][ek]["validity_gate_passed"] is False

    # Headline two-generation partial Spearman sign flip (+0.126 / -0.295 and +0.177 / -0.299)
    o3_rl = anchors["olmo3:base"]["regimes"]["M1"]["analysis"]["transitions"]["olmo3:base->rl_zero_math"]["F_exact_tok"]["per_corpus"]["pre_gen"]
    o3_sft = anchors["olmo3:base"]["regimes"]["M1"]["analysis"]["transitions"]["olmo3:base->sft"]["F_exact_tok"]["per_corpus"]["pre_gen"]
    o2_rl = anchors["olmo2:dpo"]["regimes"]["M1"]["analysis"]["transitions"]["olmo2:dpo->rlvr"]["F_exact_tok"]["per_corpus"]["pre_gen"]
    o2_sft = anchors["olmo2:base"]["regimes"]["M1"]["analysis"]["transitions"]["olmo2:base->sft"]["F_exact_tok"]["per_corpus"]["pre_gen"]

    assert_half_ulp(0.126, float(o3_rl["obs_macro_partial_given_W"]), 3, "Prose OLMo-3 RL partial|W")
    assert_half_ulp(-0.295, float(o3_sft["obs_macro_partial_given_W"]), 3, "Prose OLMo-3 SFT partial|W")
    assert_half_ulp(0.177, float(o2_rl["obs_macro_partial_given_W"]), 3, "Prose OLMo-2 RLVR partial|W")
    assert_half_ulp(-0.299, float(o2_sft["obs_macro_partial_given_W"]), 3, "Prose OLMo-2 SFT partial|W")
    assert "+0.126" in text and "-0.295" in text and "+0.177" in text and "-0.299" in text


def test_paper_a_exp1_table_a3_1_and_prose_parity() -> None:
    text = read_text(PAPER_A)
    e1 = load_json("results/v6/v6_exp1_e3_dose_and_controls.json", strict_finite=True)

    arms = e1["arms"]
    bs = e1["bootstrap_summary"]
    ms = e1["multiseed"]
    verd = e1["verdicts"]
    checks = e1["checks"]

    # --- Base KL, fp64-vs-fp32 diff, eligibility counts ---
    base_kl = float(arms["base"]["macro_kl"])
    assert_half_ulp(0.09907, base_kl, 5, "Exp1 Base macro KL (5dp)")
    assert_half_ulp(0.099070, base_kl, 6, "Exp1 Base macro KL (6dp)")
    assert_half_ulp(3.05e-9, float(checks["fp64_vs_fp32_kl_audit"]["abs_macro_diff"]), 11, "Exp1 fp64 vs fp32 diff")
    assert int(checks["common_eligibility"]["test"]["total_ineligible_cot_layer_tokens"]) == 11871
    assert int(checks["common_eligibility"]["test"]["total_cot_layer_tokens"]) == 6546016
    assert int(checks["common_eligibility"]["dev"]["total_ineligible_cot_layer_tokens"]) == 5827

    # --- Headline Exp1 verdict parity (strict half-ULP) ---
    assert_half_ulp(39.01, float(bs["sym_excl__zone1"]["macro_kl_closure_pp"]), 2, "Exp1 Zone-1 closure")
    assert_half_ulp(37.53, float(bs["sym_excl__zone1"]["macro_kl_closure_95ci"][0]) * 100.0, 2, "Exp1 Zone-1 CI lo")
    assert_half_ulp(40.51, float(bs["sym_excl__zone1"]["macro_kl_closure_95ci"][1]) * 100.0, 2, "Exp1 Zone-1 CI hi")

    verdict_checks = [
        ("full_outscale_global_minus_zone1", 4.21, 3.74, 4.70, "a_superior"),
        ("full_outscale_perlayer_minus_zone1", 0.04, -0.13, 0.20, "equivalent"),
        ("full_wtinterp_global_minus_zone1", 4.28, 3.80, 4.77, "a_superior"),
        ("zone2_postnorm_minus_zone1", -10.63, -11.12, -10.13, "b_superior"),
        ("zone2_uniform_minus_zone1", -6.20, -6.75, -5.64, "b_superior"),
        ("random_92.2_global_minus_zone1", 2.19, 1.75, 2.64, "a_superior"),
        ("static_f1_to_sr_minus_static_rand_raw", 0.69, 0.61, 0.78, "a_superior"),
        ("static_f1_raw_minus_static_rand_to_sf1", 0.48, 0.40, 0.58, "a_superior"),
        ("down_scaled_to_gate_minus_gate_raw", 0.33, 0.06, 0.60, "a_superior"),
        ("gate_scaled_to_down_minus_down_raw", -0.19, None, None, "equivalent"),
        ("up_scaled_to_down_minus_down_raw", -4.52, -4.80, -4.24, "b_superior"),
        ("comp_only__full_outscale_minus_zone1", 2.20, 1.78, 2.64, "a_superior"),
    ]
    for vkey, pt, lo, hi, exp_verdict in verdict_checks:
        vv = verd[vkey]
        assert_half_ulp(pt, float(vv["point_diff_closure_pp"]), 2, f"Exp1 verdict {vkey} point")
        if lo is not None:
            assert_half_ulp(lo, float(vv["ratio_boot_ci95_pp"][0]), 2, f"Exp1 verdict {vkey} CI95 lo")
            assert_half_ulp(hi, float(vv["ratio_boot_ci95_pp"][1]), 2, f"Exp1 verdict {vkey} CI95 hi")
        if exp_verdict is not None:
            assert vv["verdict"] == exp_verdict, f"Exp1 verdict {vkey}: expected {exp_verdict}, got {vv['verdict']}"

    # 90% CIs explicitly cited in prose
    v_pl = verd["full_outscale_perlayer_minus_zone1"]
    assert_half_ulp(-0.10, float(v_pl["ratio_boot_ci90_pp"][0]), 2, "Exp1 full_perlayer CI90 lo")
    assert_half_ulp(0.18, float(v_pl["ratio_boot_ci90_pp"][1]), 2, "Exp1 full_perlayer CI90 hi")
    assert_half_ulp(0.797, float(v_pl["wilcoxon_p"]), 3, "Exp1 full_perlayer wilcoxon p")

    v_g2d = verd["gate_scaled_to_down_minus_down_raw"]
    assert_half_ulp(-0.50, float(v_g2d["ratio_boot_ci90_pp"][0]), 2, "Exp1 gate_to_down CI90 lo")
    assert_half_ulp(0.11, float(v_g2d["ratio_boot_ci90_pp"][1]), 2, "Exp1 gate_to_down CI90 hi")
    assert_half_ulp(0.412, float(v_g2d["wilcoxon_p"]), 3, "Exp1 gate_to_down wilcoxon p")

    # gate_scaled_to_down_0.97 realized write ratio 0.9539
    w_g97 = float(arms["gate_scaled_to_down_0.97"]["perturbation_stats"]["macro_post_rmsnorm_write_rms"])
    w_down = float(arms["down_only_raw"]["perturbation_stats"]["macro_post_rmsnorm_write_rms"])
    assert_half_ulp(0.9539, w_g97 / w_down, 4, "Exp1 gate_scaled_to_down_0.97 realized write ratio")
    assert_half_ulp(-1.17, float(verd["gate_scaled_to_down_0.97_minus_down_raw"]["point_diff_closure_pp"]), 2, "Exp1 gate_0.97 diff")

    # Completion-only Zone-1 23.80% & Full_hooked 48.23%
    assert_half_ulp(23.80, float(bs["comp_only__sym_excl__zone1"]["macro_kl_closure_pp"]), 2, "Exp1 comp_only Zone-1")
    assert_half_ulp(48.23, float(bs["comp_only__full_mlp_hooked"]["macro_kl_closure_pp"]), 2, "Exp1 comp_only Full hooked")

    # Logit additivity: cosine 0.9301, squared rel residual 0.3117, norm residual 0.5583
    la = e1["logit_additivity_diagnostic"]["centered_logits"]
    assert int(la["n_tokens"]) == 55543
    assert_half_ulp(0.9301, float(la["cosine_dz_Z1_dz_Z2"]), 4, "Exp1 logit additivity cosine")
    assert_half_ulp(0.3117, float(la["additivity_residual_rel"]), 4, "Exp1 logit additivity sq rel residual")
    assert_half_ulp(0.5583, math.sqrt(float(la["additivity_residual_rel"])), 4, "Exp1 logit additivity norm residual")

    # Rotated K=5 global +6.65 pp, DiD +4.29 pp, 2-scale ratio 0.9026, Policy-2 +6.71 pp
    rh = verd["rotated_basis_headline"]
    assert rh["verdict"] == "component_matched_total_write_incompatible_does_not_count"
    assert_half_ulp(6.65, float(rh["point_diff_nat_minus_rot_pp"]), 2, "Exp1 rotated K=5 global diff")
    assert_half_ulp(6.32, float(rh["joint_ci95_pp"][0]), 2, "Exp1 rotated K=5 joint CI lo")
    assert_half_ulp(6.98, float(rh["joint_ci95_pp"][1]), 2, "Exp1 rotated K=5 joint CI hi")
    assert_half_ulp(0.073, float(rh["rotated_closure_pp_sd"]), 3, "Exp1 rotated K=5 SD")
    assert_half_ulp(83.14, float(rh["one_draw_t_test"]["t_stat_studentized"]), 2, "Exp1 rotated K=5 t_4")
    assert_half_ulp(1.25e-7, float(rh["one_draw_t_test"]["p_val_two_sided"]), 9, "Exp1 rotated K=5 p_val")

    did = rh["did_report"]
    assert_half_ulp(12.91, float(did["nat_z1_minus_rand78_pp"]), 2, "Exp1 DiD nat")
    assert_half_ulp(8.62, float(did["rot_z1_minus_rand78_pp"]), 2, "Exp1 DiD rot")
    assert_half_ulp(4.29, float(did["did_point_pp"]), 2, "Exp1 DiD point")
    assert_half_ulp(3.81, float(did["did_ci95_joint_pp"][0]), 2, "Exp1 DiD CI lo")
    assert_half_ulp(4.78, float(did["did_ci95_joint_pp"][1]), 2, "Exp1 DiD CI hi")

    r2s = verd["rotated_basis_2scale"]
    assert r2s["verdict"] == "component_matched_total_write_incompatible_does_not_count"
    assert_half_ulp(0.9026, float(r2s["write_match_mean_gate"]["ratio"]), 4, "Exp1 2-scale total write ratio")
    assert_half_ulp(0.2014, float(arms["sym_excl__zone1"]["perturbation_stats"]["macro_dy_act_down_cosine_global"]), 4, "Exp1 native act-down cos")
    rot_cos_mean = float(np.mean([
        arms[f"sym_excl__rotated_zone1_2scale_z1match_s{s}"]["perturbation_stats"]["macro_dy_act_down_cosine_global"]
        for s in (101, 102, 103, 104, 105)
    ]))
    assert_half_ulp(0.1889, rot_cos_mean, 4, "Exp1 rotated 2-scale act-down cos")

    rp2 = verd["rotated_basis_unfiltered_policy2"]
    assert_half_ulp(6.71, float(rp2["point_diff_nat_minus_rot_pp"]), 2, "Exp1 Policy-2 diff")
    assert_half_ulp(6.37, float(rp2["joint_ci95_pp"][0]), 2, "Exp1 Policy-2 CI lo")
    assert_half_ulp(7.04, float(rp2["joint_ci95_pp"][1]), 2, "Exp1 Policy-2 CI hi")
    assert_half_ulp(0.9977, float(rp2["write_match_mean_gate"]["ratio"]), 4, "Exp1 Policy-2 write ratio")

    # --- Parse Table A3.1 (all 19 rows) ---
    rows_a31 = extract_markdown_table(text, "Write RMS (`Ratio vs. Z1`)")
    assert len(rows_a31) == 19

    z1_write = float(arms["sym_excl__zone1"]["perturbation_stats"]["macro_post_rmsnorm_write_rms"])
    z1_layer_w = arms["sym_excl__zone1"]["perturbation_stats"]["per_layer_post_rmsnorm_write_rms"]

    single_a31 = [
        (0, "sym_excl__zone1", False),
        (1, "sym_excl__zone2_all", False),
        (2, "sym_excl__zone2_postnorm_matched", False),
        (3, "sym_excl__zone2_uniform_z1match", False),
        (5, "sym_excl__full_mlp_outscale_global_z1match", False),
        (6, "sym_excl__full_mlp_wtinterp_global_z1match", False),
        (7, "sym_excl__full_mlp_outscale_perlayer_z1match", False),
        (8, "sym_excl__random_92.2_global_z1match", True),
    ]
    for ridx, key, is_ms in single_a31:
        row = rows_a31[ridx]
        if is_ms:
            mrec = ms[key]
            kl_js = float(mrec["macro_kl_mean"])
            cl_js = float(mrec["macro_closure_pp_mean"])
            lo_js = float(mrec["bootstrap_stats"]["macro_kl_closure_95ci"][0]) * 100.0
            hi_js = float(mrec["bootstrap_stats"]["macro_kl_closure_95ci"][1]) * 100.0
            w_js = float(mrec["macro_post_rmsnorm_write_rms_mean"])
        else:
            kl_js = float(arms[key]["macro_kl"])
            cl_js = float(bs[key]["macro_kl_closure_pp"])
            lo_js = float(bs[key]["macro_kl_closure_95ci"][0]) * 100.0
            hi_js = float(bs[key]["macro_kl_closure_95ci"][1]) * 100.0
            w_js = float(arms[key]["perturbation_stats"]["macro_post_rmsnorm_write_rms"])

        assert_half_ulp_token(row[1], kl_js, f"TableA3.1 {key} macro KL")
        cl_tok, lo_tok, hi_tok = parse_val_and_ci_tokens(row[2])
        assert_half_ulp_token(cl_tok, cl_js, f"TableA3.1 {key} closure")
        assert_half_ulp_token(lo_tok, lo_js, f"TableA3.1 {key} CI lo")
        assert_half_ulp_token(hi_tok, hi_js, f"TableA3.1 {key} CI hi")

        wm = re.match(r"^([\d.]+)\s*\(([\d.]+)\)$", clean_md(row[3]))
        assert wm is not None, f"TableA3.1 {key} write cell parse failed: {row[3]!r}"
        assert_half_ulp_token(wm.group(1), w_js, f"TableA3.1 {key} write RMS")
        assert_half_ulp_token(wm.group(2), w_js / z1_write, f"TableA3.1 {key} write ratio vs Z1")

        # Layer ratio [min, max]
        lm = re.match(r"^\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]$", clean_md(row[4]))
        assert lm is not None, f"TableA3.1 {key} layer ratio parse failed: {row[4]!r}"
        if not is_ms:
            lw = arms[key]["perturbation_stats"]["per_layer_post_rmsnorm_write_rms"]
            lratios = [float(lw[str(l)]) / float(z1_layer_w[str(l)]) for l in range(32)]
            assert_half_ulp_token(lm.group(1), min(lratios), f"TableA3.1 {key} layer ratio min")
            assert_half_ulp_token(lm.group(2), max(lratios), f"TableA3.1 {key} layer ratio max")

    # Multi-arm rows in Table A3.1 (rows 4, 9..18)
    dose_cl = parse_slash_tokens(rows_a31[4][2], 4)
    for tok, akey in zip(
        dose_cl,
        (
            "sym_excl__full_mlp_outscale_0.125",
            "sym_excl__full_mlp_outscale_0.25",
            "sym_excl__full_mlp_outscale_0.75",
            "sym_excl__full_mlp_outscale_1.00",
        ),
    ):
        assert_half_ulp_token(tok, float(bs[akey]["macro_kl_closure_pp"]), f"TableA3.1 dose {akey}")

    def _get_cl_and_w(name: str) -> tuple[float, float]:
        if name in ms:
            return float(ms[name]["macro_closure_pp_mean"]), float(ms[name]["macro_post_rmsnorm_write_rms_mean"])
        return float(bs[name]["macro_kl_closure_pp"]), float(arms[name]["perturbation_stats"]["macro_post_rmsnorm_write_rms"])

    multi_a31_specs = [
        (9, ["static_rand7.8_raw_s42", "static_top7.8_f1_to_sr"]),
        (10, ["static_top7.8_f1_raw", "static_rand7.8_to_sf1"]),
        (11, ["static_top7.8_f1_to_z1", "static_rand7.8_to_z1"]),
        (12, ["down_only_raw", "gate_scaled_to_down", "up_scaled_to_down"]),
        (13, ["gate_only_raw", "down_scaled_to_gate", "gate_scaled_to_down_0.97"]),
        (14, ["comp_only__full_mlp_hooked", "comp_only__sym_excl__zone1", "comp_only__sym_excl__full_mlp_outscale_global_z1match"]),
        (15, ["sym_excl__rotated_zone1_raw", "sym_excl__rotated_zone1_global_z1match"]),
        (16, ["sym_excl__rotated_zone1_2scale_z1match", "sym_excl__rotated_zone1_perlayer_z1match_s101"]),
        (17, ["sym_excl__native_rand7.8_z1match", "sym_excl__rotated_rand7.8_z1match"]),
        (18, ["unfiltered__zone1", "unfiltered__rotated_zone1_global_z1match"]),
    ]
    for ridx, keys in multi_a31_specs:
        row = rows_a31[ridx]
        cl_toks = parse_slash_tokens(row[2], len(keys))
        w_toks = parse_slash_tokens(row[3], len(keys))
        for tok_cl, tok_w, key in zip(cl_toks, w_toks, keys):
            cl_js, w_js = _get_cl_and_w(key)
            assert_half_ulp_token(tok_cl, cl_js, f"TableA3.1 row{ridx} {key} closure")
            w_head = re.sub(r"\(.*\)$", "", tok_w).strip()
            assert_half_ulp_token(w_head, w_js, f"TableA3.1 row{ridx} {key} write RMS")


def test_paper_a_exp2_table3_table_a3_2_table_a3_3_and_stage2b_parity() -> None:
    text = read_text(PAPER_A)
    e1 = load_json("results/v6/v6_exp1_e3_dose_and_controls.json", strict_finite=True)
    e2 = load_json("results/v6/v6_exp2_olmo2_replication_and_capability.json")
    fa = load_json("results/v6/v6_exp2_stage2a_format_audit.json", strict_finite=True)

    s1a = e2["stages"]["stage1a"]
    s1b = e2["stages"]["stage1b"]
    s1c = e2["stages"]["stage1c"]
    s1d = e2["stages"]["stage1d"]
    s2a = e2["stages"]["stage2a"]["behavioral_analysis"]
    s2b = e2["stages"]["stage2b"]["behavioral_analysis"]

    # --- Table 3 (all 7 arms: OLMo-3 KL, OLMo-2 DPO->Ins KL, OLMo-2 SFT->Ins KL, Strict, Unparsed, Rescored, Recov) ---
    rows_t3 = extract_markdown_table(text, "GSM8K Strict `^Answer:` (`n=1,287`)")
    assert len(rows_t3) == 7

    def _e2_kl_pct(stage_d: dict[str, Any], arm: str) -> float:
        return float(stage_d["bootstrap_summary"][arm]["macro_kl_closure"]) * 100.0

    t3_specs = [
        ("Parent", 0.0, 0.0, 0.0, "sft_parent"),
        ("Zone-2", float(e1["bootstrap_summary"]["sym_excl__zone2_postnorm_matched"]["macro_kl_closure_pp"]),
         _e2_kl_pct(s1a, "sym_excl__zone2_postnorm_matched"),
         _e2_kl_pct(s1b, "sym_excl__zone2_postnorm_matched"),
         "zone2_postnorm_matched"),
        ("Rotated Zone-1", float(e1["multiseed"]["sym_excl__rotated_zone1_global_z1match"]["macro_closure_pp_mean"]),
         _e2_kl_pct(s1a, "rotated_zone1_global_z1match"),
         _e2_kl_pct(s1b, "rotated_zone1_global_z1match"),
         "rotated_zone1_global_z1match"),
        ("Full-MLP WtInterp", float(e1["bootstrap_summary"]["sym_excl__full_mlp_wtinterp_global_z1match"]["macro_kl_closure_pp"]),
         _e2_kl_pct(s1a, "full_mlp_wtinterp_global_z1match"),
         _e2_kl_pct(s1b, "full_mlp_wtinterp_global_z1match"),
         "full_mlp_wtinterp_global_z1match"),
        ("Zone-1", float(e1["bootstrap_summary"]["sym_excl__zone1"]["macro_kl_closure_pp"]),
         _e2_kl_pct(s1a, "sym_excl__zone1"),
         _e2_kl_pct(s1b, "sym_excl__zone1"),
         "zone1_top7.8"),
        ("Full-MLP Weight Swap", float(e1["bootstrap_summary"]["unfiltered__full_mlp_outscale_1.00"]["macro_kl_closure_pp"]),
         _e2_kl_pct(s1a, "full_mlp_weight_swap"),
         _e2_kl_pct(s1b, "full_mlp_weight_swap"),
         "full_mlp_weight_swap"),
        ("Donor", 100.0, 100.0, 100.0, "instruct_donor"),
    ]

    expected_double_prefix = {
        "sft_parent": 101,
        "zone2_postnorm_matched": 113,
        "rotated_zone1_global_z1match": 77,
        "full_mlp_wtinterp_global_z1match": 90,
        "zone1_top7.8": 59,
        "full_mlp_weight_swap": 44,
        "instruct_donor": 14,
    }

    for row, (prefix, kl_o3, kl_dpo, kl_sft, arm_k) in zip(rows_t3, t3_specs):
        assert clean_md(row[0]).startswith(prefix), f"Table 3 row mismatch: {row[0]!r}"
        assert_half_ulp_token(row[1], kl_o3, f"Table3 {arm_k} OLMo-3 KL")
        assert_half_ulp_token(row[2], kl_dpo, f"Table3 {arm_k} OLMo-2 DPO->Ins KL")
        assert_half_ulp_token(row[3], kl_sft, f"Table3 {arm_k} OLMo-2 SFT->Ins KL")

        fa_arm = fa["arms"][arm_k]
        s2a_arm = s2a["arm_summaries"][arm_k]

        # Strict pass@1 % (count)
        ms_strict = re.match(r"^([\d.]+)%\s*\((\d+)\)$", clean_md(row[4]))
        assert ms_strict is not None, f"Table3 {arm_k} strict cell parse failed: {row[4]!r}"
        assert_half_ulp_token(ms_strict.group(1), float(fa_arm["strict_pass_at_1"]) * 100.0, f"Table3 {arm_k} strict %")
        assert int(ms_strict.group(2)) == int(fa_arm["strict_correct"]) == int(s2a_arm["n_correct_raw"])

        # Double-prefix unparsed (total unparsed)
        ms_unp = re.match(r"^(\d+)\s*\((\d+)\s*unp\.\)$", clean_md(row[5]))
        assert ms_unp is not None, f"Table3 {arm_k} unparsed cell parse failed: {row[5]!r}"
        assert int(ms_unp.group(1)) == int(fa_arm["final_answer_double_prefix_unparsed"]) == expected_double_prefix[arm_k]
        assert int(ms_unp.group(2)) == int(fa_arm["strict_unparsed"])

        # Rescored inline pass@1 % (count)
        ms_resc = re.match(r"^([\d.]+)%\s*\((\d+)\)$", clean_md(row[6]))
        assert ms_resc is not None, f"Table3 {arm_k} rescored cell parse failed: {row[6]!r}"
        assert_half_ulp_token(ms_resc.group(1), float(fa_arm["rescored_pass_at_1"]) * 100.0, f"Table3 {arm_k} rescored %")
        assert int(ms_resc.group(2)) == int(fa_arm["rescored_correct"])

        # Rescored normalized recovery %
        if arm_k == "sft_parent":
            recov_js = 0.0
        elif arm_k == "instruct_donor":
            recov_js = 100.0
        else:
            recov_js = float(fa_arm["rescored_normalized_recovery"]) * 100.0
        assert_half_ulp_token(row[7], recov_js, f"Table3 {arm_k} rescored norm recovery")

    # --- Table A3.2 (V6-Exp2 Stage 1A-1C KL replication & Stage 1D 4-cell bridge) ---
    rows_a32 = extract_markdown_table(text, "`DPO→Instruct` (1A)")
    assert len(rows_a32) == 12

    a32_arms = [
        ("full_mlp_weight_swap", None),
        ("non_mlp_only", None),
        ("full_mlp_outscale_global_z1match", None),
        ("full_mlp_outscale_perlayer_z1match", None),
        ("full_mlp_wtinterp_global_z1match", "full_mlp_wtinterp_global_z1match"),
        ("sym_excl__zone1", "zone1"),
        ("sym_excl__zone2_all", None),
        ("sym_excl__zone2_postnorm_matched", "zone2_postnorm_matched"),
        ("sym_excl__zone2_uniform_z1match", None),
        ("rotated_zone1_global_z1match", "rotated_zone1_global_z1match"),
        ("rotated_zone1_2scale_z1match", None),
        ("native_rand7.8_z1match", None),
    ]
    bridge_cells = (
        "frozen_clean_parent_mask__fp32",
        "live_mask__fp32",
        "frozen_clean_parent_mask__bf16_decode_weights",
        "live_mask__bf16_decode_weights",
    )

    for row, (akey, bkey) in zip(rows_a32, a32_arms):
        for col_idx, st_d in ((1, s1a), (2, s1b), (3, s1c)):
            cell = clean_md(row[col_idx])
            if cell == "—":
                continue
            if akey == "native_rand7.8_z1match":
                m_nr = re.match(r"^([\d.]+)\s*/\s*([\d.]+)%\s*\(DiD\s*([+-][\d.]+)\)$", cell)
                assert m_nr is not None, f"TableA3.2 DiD cell parse failed: {cell!r}"
                assert_half_ulp_token(m_nr.group(1), _e2_kl_pct(st_d, "native_rand7.8_z1match"), f"TableA3.2 {st_d['stage']} native_rand7.8")
                assert_half_ulp_token(m_nr.group(2), _e2_kl_pct(st_d, "rotated_rand7.8_z1match"), f"TableA3.2 {st_d['stage']} rot_rand7.8")
                assert_half_ulp_token(m_nr.group(3), float(st_d["rotated_basis_did"]["point_diff"]) * 100.0, f"TableA3.2 {st_d['stage']} DiD")
            elif akey == "rotated_zone1_global_z1match":
                m_rg = re.match(r"^([\d.]+)%\s*\(([+-][\d.]+)\)$", cell)
                assert m_rg is not None
                assert_half_ulp_token(m_rg.group(1), _e2_kl_pct(st_d, akey), f"TableA3.2 {st_d['stage']} rot global")
                diff_js = -float(st_d["paired_comparisons"]["sym_excl__zone1__vs__rotated_zone1_global_z1match"]["closure_diff_a_minus_b"]) * 100.0
                assert_half_ulp_token(m_rg.group(2), diff_js, f"TableA3.2 {st_d['stage']} rot global diff")
            elif akey == "rotated_zone1_2scale_z1match":
                m_r2 = re.match(r"^([\d.]+)%\s*\(r=([\d.]+)\)$", cell)
                assert m_r2 is not None
                assert_half_ulp_token(m_r2.group(1), _e2_kl_pct(st_d, akey), f"TableA3.2 {st_d['stage']} rot 2scale")
                r_js = float(st_d["write_match_gates"][akey]["ratio"])
                assert_half_ulp_token(m_r2.group(2), r_js, f"TableA3.2 {st_d['stage']} rot 2scale ratio")
            else:
                assert_half_ulp_token(cell, _e2_kl_pct(st_d, akey), f"TableA3.2 {st_d['stage']} {akey}")

        # Stage 1D 4-cell bridge columns
        if bkey is not None:
            for col_idx, tr_key in ((4, "sft_to_instruct"), (5, "dpo_to_instruct")):
                toks = parse_slash_tokens(row[col_idx], 4)
                tr_d = s1d[tr_key]
                for tok, ck in zip(toks, bridge_cells):
                    p_kl = float(tr_d["parent_bf16_macro_kl"] if "bf16" in ck else tr_d["parent_fp32_macro_kl"])
                    a_kl = float(tr_d["cells"][ck][bkey]["macro_kl"])
                    cl_js = (1.0 - a_kl / p_kl) * 100.0
                    assert_half_ulp_token(tok, cl_js, f"TableA3.2 Stage1D {tr_key} {bkey} {ck}")

    # Verify Stage 1A/1B/1C headline per-layer contrasts in prose
    assert_half_ulp(2.14, float(s1a["paired_comparisons"]["full_mlp_outscale_perlayer_z1match__vs__sym_excl__zone1"]["closure_diff_a_minus_b"]) * 100.0, 2, "Exp2 1A perlayer-Z1")
    assert_half_ulp(5.57, float(s1b["paired_comparisons"]["full_mlp_outscale_perlayer_z1match__vs__sym_excl__zone1"]["closure_diff_a_minus_b"]) * 100.0, 2, "Exp2 1B perlayer-Z1")
    assert_half_ulp(5.47, float(s1a["paired_comparisons"]["sym_excl__zone1__vs__sym_excl__zone2_postnorm_matched"]["closure_diff_a_minus_b"]) * 100.0, 2, "Exp2 1A Z1-Z2")
    assert_half_ulp(-1.85, float(s1b["paired_comparisons"]["sym_excl__zone1__vs__sym_excl__zone2_postnorm_matched"]["closure_diff_a_minus_b"]) * 100.0, 2, "Exp2 1B Z1-Z2")
    assert_half_ulp(4.34, float(s1c["paired_comparisons"]["sym_excl__zone1__vs__sym_excl__zone2_postnorm_matched"]["closure_diff_a_minus_b"]) * 100.0, 2, "Exp2 1C Z1-Z2")

    # --- Table A3.3 (Stage 2A 8 pairwise McNemar contrasts: Strict, Holm 3 & 21, Rescored, Both-Strict-Parsed) ---
    rows_a33 = extract_markdown_table(text, "Pairwise Contrast (`A − B`)")
    assert len(rows_a33) == 8

    # Independently compute Holm-Bonferroni over the 3 focal contrasts and all 21 pairwise contrasts in pure Python
    all21_p = {k: float(v["exact_mcnemar_p"]) for k, v in s2a["pairwise_comparisons"].items()}
    holm21 = holm_bonferroni(all21_p)
    focal3_keys = [
        "zone1_top7.8__vs__zone2_postnorm_matched",
        "full_mlp_wtinterp_global_z1match__vs__zone1_top7.8",
        "zone1_top7.8__vs__rotated_zone1_global_z1match",
    ]
    holm3 = holm_bonferroni({k: all21_p[k] for k in focal3_keys})

    # Mapping: (row_idx, fa_key, s2a_key, s2a_sign)
    a33_specs = [
        (0, "instruct_donor__minus__sft_parent", "sft_parent__vs__instruct_donor", -1.0),
        (1, "full_mlp_weight_swap__minus__sft_parent", "sft_parent__vs__full_mlp_weight_swap", -1.0),
        (2, "zone1_top7.8__minus__sft_parent", "sft_parent__vs__zone1_top7.8", -1.0),
        (3, "zone1_top7.8__minus__zone2_postnorm_matched", "zone1_top7.8__vs__zone2_postnorm_matched", 1.0),
        (4, "zone1_top7.8__minus__full_mlp_wtinterp_global_z1match", "full_mlp_wtinterp_global_z1match__vs__zone1_top7.8", -1.0),
        (5, "zone1_top7.8__minus__rotated_zone1_global_z1match", "zone1_top7.8__vs__rotated_zone1_global_z1match", 1.0),
        (6, "zone1_top7.8__minus__full_mlp_weight_swap", "full_mlp_weight_swap__vs__zone1_top7.8", 1.0),  # Table row is Full-MLP - Zone-1 (sign flip on fa!)
        (7, "full_mlp_weight_swap__minus__instruct_donor", "instruct_donor__vs__full_mlp_weight_swap", -1.0),
    ]

    for ridx, fa_key, s2a_key, s2a_sign in a33_specs:
        row = rows_a33[ridx]
        s2a_cmp = s2a["pairwise_comparisons"][s2a_key]
        fa_cmp = fa["pairwise"][fa_key]
        fa_sign = -1.0 if ridx == 6 else 1.0

        # Col 1: Strict diff [lo, hi] (p)
        m_st = re.match(
            r"^([+-]?[\d.]+)\s*pp\s*\[\s*([+-]?[\d.]+)\s*,\s*([+-]?[\d.]+)\s*\]\s*\(([\d.eE+-]+)\)$",
            clean_md(row[1]),
        )
        assert m_st is not None, f"TableA3.3 row {ridx} strict parse failed: {row[1]!r}"
        s_diff = s2a_sign * float(s2a_cmp["point_diff"]) * 100.0
        if ridx == 0:
            # Row 0 (Donor Margin) uses canonical donor_vs_parent / validity_gate CI
            s_ci = sorted([float(s2a["donor_vs_parent"]["ci95"][0]) * 100.0, float(s2a["donor_vs_parent"]["ci95"][1]) * 100.0])
        else:
            s_ci = sorted([s2a_sign * float(s2a_cmp["ci95"][0]) * 100.0, s2a_sign * float(s2a_cmp["ci95"][1]) * 100.0])
        assert_half_ulp_token(m_st.group(1), s_diff, f"TableA3.3 {fa_key} strict diff")
        assert_half_ulp_token(m_st.group(2), s_ci[0], f"TableA3.3 {fa_key} strict CI lo")
        assert_half_ulp_token(m_st.group(3), s_ci[1], f"TableA3.3 {fa_key} strict CI hi")
        assert_half_ulp_token(m_st.group(4), float(s2a_cmp["exact_mcnemar_p"]), f"TableA3.3 {fa_key} strict McNemar p")

        # Col 2: Holm (3 / 21)
        h_cell = clean_md(row[2])
        if s2a_key in holm3:
            h3_tok, h21_tok = parse_slash_tokens(h_cell, 2)
            assert_half_ulp_token(h3_tok, holm3[s2a_key], f"TableA3.3 {s2a_key} Holm-3")
            assert_half_ulp_token(h21_tok, holm21[s2a_key], f"TableA3.3 {s2a_key} Holm-21")
        elif "(" in h_cell:
            m_h21 = re.search(r"\(([\d.eE+-]+)\)", h_cell)
            assert m_h21 is not None
            assert_half_ulp_token(m_h21.group(1), holm21[s2a_key], f"TableA3.3 {s2a_key} Holm-21")

        # Col 3: Rescored diff [lo, hi] (p)
        m_re = re.match(
            r"^([+-]?[\d.]+)\s*pp\s*\[\s*([+-]?[\d.]+)\s*,\s*([+-]?[\d.]+)\s*\]\s*\(([\d.eE+-]+)\)$",
            clean_md(row[3]),
        )
        assert m_re is not None, f"TableA3.3 row {ridx} rescored parse failed: {row[3]!r}"
        r_d = fa_cmp["rescored"]
        r_diff = fa_sign * float(r_d["point_diff_pp"])
        r_ci = sorted([fa_sign * float(r_d["ci95_pp"][0]), fa_sign * float(r_d["ci95_pp"][1])])
        assert_half_ulp_token(m_re.group(1), r_diff, f"TableA3.3 {fa_key} rescored diff")
        assert_half_ulp_token(m_re.group(2), r_ci[0], f"TableA3.3 {fa_key} rescored CI lo")
        assert_half_ulp_token(m_re.group(3), r_ci[1], f"TableA3.3 {fa_key} rescored CI hi")
        assert_half_ulp_token(m_re.group(4), float(r_d["exact_mcnemar_p"]), f"TableA3.3 {fa_key} rescored McNemar p")

        # Col 4: Both-Strict-Parsed (n, diff, p)
        m_bp = re.match(r"^([\d,]+),\s*([+-]?[\d.]+)\s*pp\s*\(([\d.eE+-]+)\)$", clean_md(row[4]))
        assert m_bp is not None, f"TableA3.3 row {ridx} both-parsed parse failed: {row[4]!r}"
        bp_d = fa_cmp["both_strict_parsed_subgroup"]
        assert int(m_bp.group(1).replace(",", "")) == int(bp_d["n"])
        assert_half_ulp_token(m_bp.group(2), fa_sign * float(bp_d["point_diff_pp"]), f"TableA3.3 {fa_key} both-parsed diff")
        assert_half_ulp_token(m_bp.group(3), float(bp_d["exact_mcnemar_p"]), f"TableA3.3 {fa_key} both-parsed p")

    # --- Stage 2B neutral-prompt diagnostic (cap 12.0%, donor margin +4.0 pp, p=0.115) ---
    vg2b = s2b["validity_gate"]
    assert vg2b["passed"] is False
    assert_half_ulp(12.0, float(vg2b["parent_cap_hit_rate"]) * 100.0, 1, "Stage 2B base cap %")
    assert_half_ulp(4.0, float(vg2b["donor_margin_point"]) * 100.0, 1, "Stage 2B donor margin pp")
    assert_half_ulp(-0.5, float(vg2b["donor_margin_ci95"][0]) * 100.0, 1, "Stage 2B donor margin CI lo")
    assert_half_ulp(8.5, float(vg2b["donor_margin_ci95"][1]) * 100.0, 1, "Stage 2B donor margin CI hi")
    assert_half_ulp(0.115, float(vg2b["donor_mcnemar_p"]), 3, "Stage 2B donor McNemar p")
    assert int(s2b["arm_summaries"]["base_parent"]["n_correct_raw"]) == 7
    assert int(s2b["arm_summaries"]["instruct_donor"]["n_correct_raw"]) == 15
    assert_half_ulp(21.5, float(s2b["arm_summaries"]["base_parent"]["parse_rate"]) * 100.0, 1, "Stage 2B base parse rate %")


def test_paper_a_headline_prose_claims_present_and_exact() -> None:
    """Guard Abstract & Sections 3-5 headline prose strings against silent drift from raw JSONs."""
    text = read_text(PAPER_A)
    e1 = load_json("results/v6/v6_exp1_e3_dose_and_controls.json", strict_finite=True)
    e2 = load_json("results/v6/v6_exp2_olmo2_replication_and_capability.json")
    fa = load_json("results/v6/v6_exp2_stage2a_format_audit.json", strict_finite=True)
    e3 = load_json("results/v6/v6_exp3_directional_curvature_and_fisher.json", strict_finite=True)

    # Exp1 prose anchors
    for needle in (
        "0.099070",
        "39.01% [37.53, 40.51]",
        "+4.21 pp [+3.74, +4.70]",
        "+4.28 pp [+3.80, +4.77]",
        "+0.04 pp [95% CI -0.13, +0.20; 90% CI -0.10, +0.18]",
        "+10.63 pp [+10.13, +11.12]",
        "+6.20 pp [+5.64, +6.75]",
        "+2.19 pp [+1.75, +2.64]",
        "+0.69 pp [+0.61, +0.78]",
        "+0.48 pp [+0.40, +0.58]",
        "+0.33 pp [+0.06, +0.60]",
        "-0.19 pp [90% CI -0.50, +0.11]",
        "-4.52 pp [-4.80, -4.24]",
        "0.9539",
        "23.80%",
        "+2.20 pp [+1.78, +2.64]",
        "0.9301",
        "0.3117",
        "0.5583",
        "+6.65 pp [joint 95% CI +6.32, +6.98]",
        "DiD = +4.29 pp [+3.81, +4.78]",
        "0.9026",
        "+6.71 pp [+6.37, +7.04]",
        "component_matched_total_write_incompatible_does_not_count",
    ):
        assert needle in text, f"Missing Exp1 headline prose claim in Paper A: {needle!r}"

    # Verify Exp1 ratio of 0.9026 & Policy-2 6.71 match JSON
    assert_half_ulp(0.9026, float(e1["verdicts"]["rotated_basis_2scale"]["write_match_mean_gate"]["ratio"]), 4, "Prose 2-scale ratio")
    assert_half_ulp(6.71, float(e1["verdicts"]["rotated_basis_unfiltered_policy2"]["point_diff_nat_minus_rot_pp"]), 2, "Prose Policy-2 diff")

    # Exp2 & Format Audit prose anchors
    for needle in (
        "+2.14 pp [+1.88, +2.38]",
        "+5.57 pp [+5.16, +5.96]",
        "+5.47 pp [+5.09, +5.85]",
        "-1.85 pp [-2.41, -1.29]",
        "+4.34 pp [+3.57, +5.12]",
        "+20.36 pp [+17.56, +23.15]",
        "Zone-1 − Zone-2 = -0.31 pp [-1.86, +1.24], p = 0.769",
        "Zone-1 − WtInterp = -0.47 pp [-1.86, +0.93], p = 0.586",
        "+9.01 pp [+6.60, +11.42]",
        "72.0%",
        "12.0% > 3%",
        "+4.0 pp [-0.5, +8.5]",
    ):
        assert needle in text, f"Missing Exp2/Audit headline prose claim in Paper A: {needle!r}"
    assert_half_ulp(12.51, float(fa["donor_margin_rescored_pp"]), 2, "Prose rescored donor margin")
    assert_half_ulp(20.36, float(e2["stages"]["stage2a"]["behavioral_analysis"]["validity_gate"]["donor_margin_point"]) * 100.0, 2, "Prose strict donor margin")

    # Exp3 prose anchors
    for needle in (
        "1,870× [1,635, 2,144]",
        "527× [446, 616]",
        "123.1×",
        "4.56×",
        "0.22×",
        "0.88×",
        "15.88",
        "11.03",
        "2.90",
        "2.32",
        "+0.1260",
        "-0.2950",
        "+0.1770",
        "-0.2992",
    ):
        assert needle in text, f"Missing Exp3 headline prose claim in Paper A: {needle!r}"
    assert_half_ulp(1870.0, float(e3["stage1_directional_curvature"]["trained_update_contrasts"]["olmo3_R_off_RL_over_SFT_M1"]["pre_gen"]["tok_weighted"]["point"]), 0, "Prose RL/SFT")


# ===========================================================================
# PROVENANCE MANIFEST CHECKS (present artifacts NOW; full check when complete)
# ===========================================================================
def test_v6_manifest_present_artifacts_sha256_valid() -> None:
    assert MANIFEST_JSON.exists(), f"Missing provenance manifest: {MANIFEST_JSON}"
    manifest = load_json("results/v6/v6_execution_provenance_manifest.json", strict_finite=True)
    _assert_all_finite(manifest)

    present_checked = 0
    for name, meta in manifest["v6_result_artifacts"].items():
        if meta.get("status") != "present":
            continue
        fpath = REPO_ROOT / meta["path"]
        assert fpath.exists(), f"Manifest artifact missing on disk: {fpath}"
        assert fpath.stat().st_size == int(meta["bytes"]), (
            f"Byte-size mismatch for {name}: disk={fpath.stat().st_size} vs manifest={meta['bytes']}"
        )
        assert _sha256_file(fpath) == meta["sha256"], f"SHA-256 mismatch for {name}"
        present_checked += 1
    assert present_checked >= 3, f"Expected >= 3 present V6 artifacts in manifest, checked {present_checked}"


@pytest.mark.skipif(not _manifest_is_complete(), reason="v6_execution_provenance_manifest.json complete==False pending Exp4/final rebuild")
def test_v6_manifest_complete_all_sha256_and_zero_unexpected_nonfinite() -> None:
    manifest = load_json("results/v6/v6_execution_provenance_manifest.json", strict_finite=True)
    _assert_all_finite(manifest)
    assert manifest["complete"] is True
    assert manifest["missing_artifacts"] == []
    assert manifest["unexpected_nonfinite_artifacts"] == []

    artifacts = manifest["v6_result_artifacts"]
    assert len(artifacts) >= 5
    for name, meta in artifacts.items():
        assert meta["status"] == "present", f"Artifact {name} not marked present in complete manifest"
        fpath = REPO_ROOT / meta["path"]
        assert fpath.exists(), f"Missing artifact on disk: {fpath}"
        assert fpath.stat().st_size == int(meta["bytes"]), f"Byte-size mismatch for {name}"
        assert _sha256_file(fpath) == meta["sha256"], f"SHA-256 mismatch for {name}"
        if "nonfinite_audit" in meta:
            assert meta["nonfinite_audit"]["audit_passed"] is True
            assert int(meta["nonfinite_audit"]["unexpected_nonfinite_count"]) == 0

    # Verify Exp4 per-checkpoint fingerprints, script hashes, and HF commits are all non-null (11/11)
    exp4_fps = manifest["dependency_fingerprints"]["v6_exp4_e1_intervention_identification.json"]["exp4_modules_by_checkpoint"]
    exp4_hw = manifest["gpu_hardware_metadata"]["v6_exp4_e1_intervention_identification.json"]["exp4_gpu_by_checkpoint"]
    n_ckpts = 0
    for mod_k, ck_map in exp4_fps.items():
        for ck, fp_d in ck_map.items():
            assert fp_d.get("run_fingerprint"), f"Missing Exp4 run_fingerprint for {mod_k}/{ck}"
            assert fp_d.get("entry_script_sha256"), f"Missing Exp4 entry_script_sha256 for {mod_k}/{ck}"
            hw_d = exp4_hw[mod_k][ck]
            assert hw_d.get("device_name"), f"Missing Exp4 device_name for {mod_k}/{ck}"
            assert hw_d.get("hf_commit"), f"Missing Exp4 hf_commit for {mod_k}/{ck}"
            n_ckpts += 1
    assert n_ckpts == 11, f"Expected 11 Exp4 checkpoints in manifest, found {n_ckpts}"

    # Verify manuscript & figure deliverables exist and match SHA-256 on disk
    delivs = manifest.get("v6_manuscripts_and_figures", {})
    assert len(delivs) == 20, f"Expected 20 deliverables (4 text + 16 figs) in manifest, found {len(delivs)}"
    for rel, meta in delivs.items():
        assert meta.get("exists") is True, f"Deliverable missing in manifest: {rel}"
        fpath = REPO_ROOT / rel
        assert fpath.exists(), f"Deliverable missing on disk: {fpath}"
        assert fpath.stat().st_size == int(meta["bytes"]), f"Deliverable byte-size mismatch: {rel}"
        assert _sha256_file(fpath) == meta["sha256"], f"Deliverable SHA-256 mismatch: {rel}"


# ===========================================================================
# PAPER B TESTS (AUTO-ACTIVATE WHEN PAPER B & EXP4 LAND)
# ===========================================================================
@pytest.mark.skipif(not PAPER_B.exists(), reason="Paper B manuscript not yet landed")
def test_paper_b_all_gfm_tables_valid() -> None:
    text = read_text(PAPER_B)
    n_tables = validate_all_gfm_tables(text, min_tables=12, doc_label="Paper B")
    assert n_tables == 12, f"Expected 12 GFM tables in Paper B, found {n_tables}"


@pytest.mark.skipif(not PAPER_B.exists(), reason="Paper B manuscript not yet landed")
def test_paper_b_figures_exist_and_referenced() -> None:
    text = read_text(PAPER_B)
    assert "file:///" not in text, "Paper B must not contain absolute file:/// links"

    expected_stems = [f"paper_b_fig{i}" for i in range(1, 5)]
    for stem in expected_stems:
        for ext in (".png", ".pdf"):
            p = FIG_DIR / f"{stem}{ext}"
            assert p.exists() and p.stat().st_size > 0, f"Paper B figure missing or empty: {p}"
        assert f"figures/{stem}.png" in text, f"Paper B missing inline image reference to figures/{stem}.png"

    fig_links = re.findall(r"\[[^\]]*\]\((figures/[^)]+)\)", text)
    assert len(fig_links) >= 4
    for rel in fig_links:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Broken figure link in Paper B: {rel}"


@pytest.mark.skipif(not PAPER_B.exists(), reason="Paper B manuscript not yet landed")
def test_paper_b_no_banned_overclaims_and_mandatory_disclosures() -> None:
    text = read_text(PAPER_B)

    # Strictly forbidden phrases (or affirmative overclaims unless explicitly retired/negated)
    assert_no_affirmative_overclaim(text, r"\bH200\b", None, "Paper B")
    assert_no_affirmative_overclaim(
        text,
        r"Energy-vs\.-Curvature",
        r"(?:retired|refut|falsif|avoid|not|misnomer|does not|cannot)",
        "Paper B",
    )
    assert_no_affirmative_overclaim(
        text,
        r"linear mixer",
        r"(?:retired|refut|falsif|not a|avoid|rejected|misnomer)",
        "Paper B",
    )
    assert_no_affirmative_overclaim(
        text,
        r"lexical-first",
        r"(?:retired|refut|falsif|not|cannot|confound|overclaim|without|replace)",
        "Paper B",
    )
    assert_no_affirmative_overclaim(
        text,
        r"Hill\s+(?:\$?R\^2\$?|R²)\s*=\s*0\.997",
        r"(?:retired|decorative|overfit|do not|not claim|excluded|dropped)",
        "Paper B",
    )

    # Mandatory disclosures & Gate 3 P0 regression guards required by Paper B specification
    assert "[Legacy 4L]" in text, "Paper B must include explicit '[Legacy 4L]' disclosure"
    assert re.search(r"8\.33[×x]", text), "Paper B must include explicit '8.33x' / '8.33×' Peak LR disclosure"
    assert "## References" in text, "Paper B must include a complete References section"
    assert "Preprint / arXiv" not in text, "Paper B References must contain exact identifiers, not 'Preprint / arXiv' placeholders"
    for banned_b in (
        r"17[` ]*cal\s*/\s*[` ]*13[` ]*eval",
        r"Held-Out Protocol Stabilization",
        r"collapse cleanly to unity",
        r"Resolving Both Signs",
        r"reflect rare top-\$?k\$? routing boundary flips",
        r"negligible ensemble bias",
    ):
        assert_no_affirmative_overclaim(text, banned_b, None, "Paper B")

    plot_b_src = read_text(ROOT / "v6_physics" / "plot_paper_b.py")
    assert "Resolving Both Signs" not in plot_b_src, "plot_paper_b.py Fig 1B must not say 'Resolving Both Signs'"
    assert "Clean packed:" not in plot_b_src, "plot_paper_b.py Fig 4B must label 1.66x as 'Clean unpadded:', not 'Clean packed:'"


@pytest.mark.skipif(not PAPER_B.exists(), reason="Paper B manuscript not yet landed")
def test_paper_b_v5_2_e2_padding_and_3domain_parity() -> None:
    text = read_text(PAPER_B)
    e2 = load_json("results/v5_2/v5_2_e2_domain_and_padding_bridge.json", strict_finite=True)

    # Verify E2 Part A & Part B JSON invariants
    gates = e2["global_part_a_gates"]
    assert gates["n_layer_cells_checked"] == 48 and gates["n_layer_cells_pass"] == 48
    assert gates["worst_cell_abs_frac_diff"] == 0.0 and gates["all_pass"] is True

    pa = e2["part_a_three_domain_single_layer"]
    pb = e2["part_b_padding_factorial_bridge"]

    # arm1 == arm1b bitwise 0.0 parity on real tokens
    for mkey in ("base", "rl_zero_math"):
        meq = pb[mkey]["masking_equivalence"]
        assert meq["logit_parity"]["max_abs_real_logit_diff_arm1_vs_arm1b"] == 0.0
        for mode in ("zero", "cond_mean"):
            assert meq["arm1_vs_arm1b"]["by_mode"][mode]["kl_nat_abs_diff"] == 0.0

    # Key E2 Part B numbers (RoM 1.655 [1.555, 1.758] vs MoL 1.894; all/all collapse)
    arm0_z = pb["base"]["arms"]["arm0_unpadded_clean"]["four_layer_mean"]["zero"]
    assert_half_ulp(1.655, float(arm0_z["ratio_of_means_rot_over_nat_kl"]["mean"]), 3, "E2 Part B Base zero RoM")
    assert_half_ulp(1.894, float(arm0_z["mean_of_layer_rot_over_nat_kl"]["mean"]), 3, "E2 Part B Base zero MoL")
    assert_half_ulp(1.555, float(arm0_z["cluster_bootstrap"]["rot_over_nat_kl_ci95"][0]), 3, "E2 Part B CI lo")
    assert_half_ulp(1.758, float(arm0_z["cluster_bootstrap"]["rot_over_nat_kl_ci95"][1]), 3, "E2 Part B CI hi")

    # Verify E2 Part A & Part B headline values are present in Paper B and match JSON to half-ULP
    # Check 3-domain Base RoM zero values across D_pre, D_math, D_code
    for dom in ("D_pre", "D_math", "D_code"):
        val_z = float(pa["base"][dom]["four_layer_mean"]["zero"]["ratio_of_means_rot_over_nat_kl"]["mean"])
        val_c = float(pa["base"][dom]["four_layer_mean"]["cond_mean"]["ratio_of_means_rot_over_nat_kl"]["mean"])
        # Match printed 3-dp or 2-dp token in Paper B
        assert (f"{val_z:.3f}" in text or f"{val_z:.2f}" in text), (
            f"Paper B missing E2 Part A Base {dom} zero RoM ({val_z:.3f})"
        )
        assert (f"{val_c:.3f}" in text or f"{val_c:.2f}" in text), (
            f"Paper B missing E2 Part A Base {dom} cond_mean RoM ({val_c:.3f})"
        )

    # Check Part B key 2x2 cells (real/real and all/all)
    for cell_k in ("f_cal_real_score_real", "f_cal_all_score_all"):
        v_z = float(pb["base"]["factorial_2x2"][cell_k]["four_layer_mean"]["zero"]["ratio_of_means_rot_over_nat_kl"]["mean"])
        v_c = float(pb["base"]["factorial_2x2"][cell_k]["four_layer_mean"]["cond_mean"]["ratio_of_means_rot_over_nat_kl"]["mean"])
        assert (f"{v_z:.3f}" in text or f"{v_z:.2f}" in text), (
            f"Paper B missing E2 Part B Base {cell_k} zero RoM ({v_z:.3f})"
        )
        assert (f"{v_c:.3f}" in text or f"{v_c:.2f}" in text), (
            f"Paper B missing E2 Part B Base {cell_k} cond_mean RoM ({v_c:.3f})"
        )


def _parse_bracket_list(cell: str, expected_n: int = 4) -> tuple[str, ...]:
    s = clean_md(cell)
    m = re.match(r"^\[(.*)\]$", s)
    assert m is not None, f"Expected bracketed list in {cell!r}"
    parts = [p.strip() for p in m.group(1).split(",")]
    assert len(parts) == expected_n, f"Expected {expected_n} items in {cell!r}, got {parts}"
    return tuple(parts)


@pytest.mark.skipif(
    not (PAPER_B.exists() and EXP4_JSON.exists()),
    reason="Paper B manuscript and/or v6_exp4_e1_intervention_identification.json not yet landed",
)
def test_paper_b_table1_and_table_a2_1_six_arm_trajectories_parity() -> None:
    text = read_text(PAPER_B)
    e4 = load_json("results/v6/v6_exp4_e1_intervention_identification.json", strict_finite=True)
    _assert_all_finite(e4)
    assert e4["complete_all_modules"] is True

    mods = e4["modules"]
    t1_rows = extract_markdown_table(text, "`FS_PostNormEM` | `PerTok` | Primary Matched 95% Satt. CI")
    assert len(t1_rows) == 16

    t1_spec = [
        ("olmo3", "stage1-step0", "zero", "rot_FS_PostNormEM", False),
        ("olmo3", "stage1-step0", "cond_mean", "rot_FS_PostNormEM", False),
        ("olmo3", "stage1-step4000", "zero", "rot_FS_PostNormEM", False),
        ("olmo3", "stage1-step4000", "cond_mean", "rot_FS_PostNormEM", False),
        ("olmo3", "stage1-step28000", "zero", "rot_FS_PostNormEM", False),
        ("olmo3", "stage1-step28000", "cond_mean", "rot_FS_PostNormEM", False),
        ("olmo3", "stage1-step1413814", "zero", "rot_FS_PostNormEM", True),
        ("olmo3", "stage1-step1413814", "cond_mean", "rot_FS_PostNormEM", False),
        ("pythia6.9b", "step0", "zero", "rot_FS_WriteEM", True),
        ("pythia6.9b", "step0", "cond_mean", "rot_FS_WriteEM", True),
        ("pythia6.9b", "step512", "zero", "rot_FS_WriteEM", True),
        ("pythia6.9b", "step512", "cond_mean", "rot_FS_WriteEM", True),
        ("pythia6.9b", "step2000", "zero", "rot_FS_WriteEM", True),
        ("pythia6.9b", "step2000", "cond_mean", "rot_FS_WriteEM", True),
        ("pythia6.9b", "step143000", "zero", "rot_FS_WriteEM", True),
        ("pythia6.9b", "step143000", "cond_mean", "rot_FS_WriteEM", True),
    ]

    for row, (mod_k, ck, mode, prim_arm, has_valid_pertok) in zip(t1_rows, t1_spec):
        arms = mods[mod_k]["by_checkpoint"][ck]["checkpoint_summary"]["modes"][mode]["arms"]
        for col_idx, arm_k in ((2, "rot_raw"), (3, "rot_EM_prefix"), (4, "rot_FS_ActEM"), (5, "rot_FS_WriteEM")):
            pt = float(arms[arm_k]["anova_layer_aware"]["MoL"]["point"])
            assert_half_ulp_token(row[col_idx], pt, f"PaperB Table1 {mod_k} {ck} {mode} {arm_k}")

        if mod_k == "olmo3":
            pt_pn = float(arms["rot_FS_PostNormEM"]["anova_layer_aware"]["MoL"]["point"])
            assert_half_ulp_token(row[6], pt_pn, f"PaperB Table1 {mod_k} {ck} {mode} PostNormEM")
        else:
            assert clean_md(row[6]) == "=Write"

        pt_cell = clean_md(row[7])
        if mod_k == "olmo3" and ck == "stage1-step1413814" and mode == "cond_mean":
            assert pt_cell.rstrip("\\") == "invalid"
            assert arms["rot_FS_PostNormEM_PerTok"]["valid_match"] is False
            assert int(arms["rot_FS_PostNormEM_PerTok"]["n_invalid_cells"]) == 15
        elif has_valid_pertok:
            pt_key = "rot_FS_PostNormEM_PerTok" if mod_k == "olmo3" else "rot_FS_WriteEM_PerTok"
            assert arms[pt_key]["valid_match"] is True
            assert_half_ulp_token(pt_cell, float(arms[pt_key]["anova_layer_aware"]["MoL"]["point"]), f"PaperB Table1 {mod_k} {ck} {mode} PerTok")
        else:
            assert pt_cell == "—"

        ci = arms[prim_arm]["anova_layer_aware"]["MoL"]["ci95_satt"]
        lo_tok, hi_tok = _parse_bracket_list(row[8], 2)
        assert_half_ulp_token(lo_tok, float(ci[0]), f"PaperB Table1 {mod_k} {ck} {mode} CI lo")
        assert_half_ulp_token(hi_tok, float(ci[1]), f"PaperB Table1 {mod_k} {ck} {mode} CI hi")

    # --- Table A2.1 (all 16 per-layer rows L4, L12, L20, L28) ---
    a21_rows = extract_markdown_table(text, "`FS_PostNormEM` `[L4, L12, L20, L28]`")
    assert len(a21_rows) == 16
    for row, (mod_k, ck, mode, _, _) in zip(a21_rows, t1_spec):
        lyrs = mods[mod_k]["by_checkpoint"][ck]["layers"]
        for col_idx, arm_k in ((2, "rot_raw"), (3, "rot_FS_WriteEM")):
            toks = _parse_bracket_list(row[col_idx], 4)
            for L, tok in zip(("4", "12", "20", "28"), toks):
                val = float(lyrs[L]["modes"][mode]["arm_summaries"][arm_k]["rot_over_nat"]["mean"])
                assert_half_ulp_token(tok, val, f"PaperB TableA2.1 {mod_k} {ck} {mode} L{L} {arm_k}")
        if mod_k == "olmo3":
            toks = _parse_bracket_list(row[4], 4)
            for L, tok in zip(("4", "12", "20", "28"), toks):
                val = float(lyrs[L]["modes"][mode]["arm_summaries"]["rot_FS_PostNormEM"]["rot_over_nat"]["mean"])
                assert_half_ulp_token(tok, val, f"PaperB TableA2.1 {mod_k} {ck} {mode} L{L} PostNormEM")
        else:
            assert clean_md(row[4]) == "=Write"


@pytest.mark.skipif(
    not (PAPER_B.exists() and EXP4_JSON.exists()),
    reason="Paper B manuscript and/or v6_exp4_e1_intervention_identification.json not yet landed",
)
def test_paper_b_tables_a2_2_a2_3_sensitivity_and_dose_parity() -> None:
    text = read_text(PAPER_B)
    e4 = load_json("results/v6/v6_exp4_e1_intervention_identification.json", strict_finite=True)
    mods = e4["modules"]

    # --- Table A2.2 (8 controlled sensitivity contrasts + Q1 share, 10 rows) ---
    a22_rows = extract_markdown_table(text, "`Q1` Share of `cond - zero`")
    assert len(a22_rows) == 10

    for m_idx, (mod_k, ck) in enumerate((("olmo3", "stage1-step1413814"), ("pythia6.9b", "step143000"))):
        lyrs = mods[mod_k]["by_checkpoint"][ck]["layers"]
        layer_vals: dict[str, list[float]] = {k: [] for k in ("cal", "xfit", "oracle", "sw", "sp", "pt", "pm_pre", "pm_post", "dc")}
        for l_idx, L in enumerate(("4", "12", "20", "28")):
            row = a22_rows[m_idx * 5 + l_idx]
            ld = lyrs[L]
            sc = ld["sensitivity_contrasts"]

            cal_v = float(ld["modes"]["cond_mean"]["native"]["kl_mean"]) / float(ld["modes"]["zero"]["native"]["kl_mean"])
            xfit_v = float(sc["nat_cond_xfit_mu"]["cond_over_zero"])
            ora_v = float(sc["nat_cond_oracle_eval_mu"]["cond_over_zero"])
            sw_v = float(sc["nat_cond_scaled_to_zero_write"]["cond_over_zero"])
            sp_v = float(sc["nat_cond_scaled_to_zero_postnorm"]["cond_over_zero"]) if mod_k == "olmo3" else sw_v
            pt_key = "nat_cond_pertok_to_zero_postnorm" if mod_k == "olmo3" else "nat_cond_pertok_to_zero_write"
            pt_v = float(sc[pt_key]["cond_over_zero"])
            pm_pre_raw = sc["nat_zero_plus_perm_mu_write_matched"]["pre_write_matched_over_zero"]
            pm_pre = float(pm_pre_raw["mean"] if isinstance(pm_pre_raw, dict) else pm_pre_raw)
            pm_post_raw = sc["nat_zero_plus_perm_mu_write_matched"].get("postnorm_matched_over_zero")
            pm_post = float(pm_post_raw["mean"] if isinstance(pm_post_raw, dict) else pm_post_raw) if pm_post_raw is not None else None
            dc_v = float(sc["nat_dc_only"]["over_nat_zero"])

            layer_vals["cal"].append(cal_v)
            layer_vals["xfit"].append(xfit_v)
            layer_vals["oracle"].append(ora_v)
            layer_vals["sw"].append(sw_v)
            layer_vals["sp"].append(sp_v)
            layer_vals["pt"].append(pt_v)
            layer_vals["pm_pre"].append(pm_pre)
            if pm_post is not None:
                layer_vals["pm_post"].append(float(pm_post))
            layer_vals["dc"].append(dc_v)

            assert_half_ulp_token(row[1], cal_v, f"TableA2.2 {mod_k} L{L} cal")
            assert_half_ulp_token(row[2], xfit_v, f"TableA2.2 {mod_k} L{L} xfit")
            assert_half_ulp_token(row[3], ora_v, f"TableA2.2 {mod_k} L{L} oracle")
            assert_half_ulp_token(row[4], sw_v, f"TableA2.2 {mod_k} L{L} scaled_write")
            if mod_k == "olmo3":
                assert_half_ulp_token(row[5], sp_v, f"TableA2.2 {mod_k} L{L} scaled_postnorm")
            else:
                assert clean_md(row[5]) == "=Write"
            assert_half_ulp_token(row[6], pt_v, f"TableA2.2 {mod_k} L{L} pertok")
            p1_tok, p2_tok = parse_slash_tokens(row[7], 2)
            assert_half_ulp_token(p1_tok, pm_pre, f"TableA2.2 {mod_k} L{L} perm_mu pre")
            if mod_k == "olmo3":
                assert_half_ulp_token(p2_tok, float(pm_post), f"TableA2.2 {mod_k} L{L} perm_mu post")
            else:
                assert p2_tok == "—"
            assert_half_ulp_token(row[8], dc_v, f"TableA2.2 {mod_k} L{L} dc_only")

            # Q1 share of total (cond - zero) excess KL
            qs = ld["nat_quintiles_Q1_Q5"]["quintiles"]
            q1_num = float(qs["Q1"]["n_tokens"]) * float(qs["Q1"]["kl_cond_minus_zero"])
            tot_den = sum(float(qs[q]["n_tokens"]) * float(qs[q]["kl_cond_minus_zero"]) for q in ("Q1", "Q2", "Q3", "Q4", "Q5"))
            q1_pct = (q1_num / tot_den) * 100.0
            assert_half_ulp_token(row[9], q1_pct, f"TableA2.2 {mod_k} L{L} Q1 share %")

        # MoL summary row
        mrow = a22_rows[m_idx * 5 + 4]
        assert_half_ulp_token(mrow[1], float(np.mean(layer_vals["cal"])), f"TableA2.2 {mod_k} MoL cal")
        assert_half_ulp_token(mrow[2], float(np.mean(layer_vals["xfit"])), f"TableA2.2 {mod_k} MoL xfit")
        assert_half_ulp_token(mrow[3], float(np.mean(layer_vals["oracle"])), f"TableA2.2 {mod_k} MoL oracle")
        assert_half_ulp_token(mrow[4], float(np.mean(layer_vals["sw"])), f"TableA2.2 {mod_k} MoL sw")
        if mod_k == "olmo3":
            assert_half_ulp_token(mrow[5], float(np.mean(layer_vals["sp"])), f"TableA2.2 {mod_k} MoL sp")
        assert_half_ulp_token(mrow[6], float(np.mean(layer_vals["pt"])), f"TableA2.2 {mod_k} MoL pt")
        mp1, mp2 = parse_slash_tokens(mrow[7], 2)
        assert_half_ulp_token(mp1, float(np.mean(layer_vals["pm_pre"])), f"TableA2.2 {mod_k} MoL perm_mu pre")
        if mod_k == "olmo3":
            assert_half_ulp_token(mp2, float(np.mean(layer_vals["pm_post"])), f"TableA2.2 {mod_k} MoL perm_mu post")
        assert_half_ulp_token(mrow[8], float(np.mean(layer_vals["dc"])), f"TableA2.2 {mod_k} MoL dc")

    # --- Table A2.3 (Dose curves alpha in {0.25, 0.50, 1.00}, 4 rows) ---
    a23_rows = extract_markdown_table(text, "Primary Matched `rot/nat` (`0.25 / 0.50 / 1.00`)")
    assert len(a23_rows) == 4
    a23_spec = [
        ("olmo3", "stage1-step1413814", "zero"),
        ("olmo3", "stage1-step1413814", "cond_mean"),
        ("pythia6.9b", "step143000", "zero"),
        ("pythia6.9b", "step143000", "cond_mean"),
    ]
    for row, (mod_k, ck, mode) in zip(a23_rows, a23_spec):
        lyrs = mods[mod_k]["by_checkpoint"][ck]["layers"]
        nat_toks = parse_slash_tokens(row[1], 3)
        raw_toks = parse_slash_tokens(row[2], 3)
        mat_head = re.sub(r"\(.*\)$", "", clean_md(row[3])).strip()
        mat_toks = parse_slash_tokens(mat_head, 3)
        for idx, alpha in enumerate(("0.25", "0.50", "1.00")):
            nat_mean = float(np.mean([lyrs[L]["dose_curves"][mode]["native"][alpha]["kl_mean"] for L in ("4", "12", "20", "28")]))
            raw_mean = float(np.mean([lyrs[L]["dose_curves"][mode]["rot_raw_alpha"][alpha]["rot_over_nat"]["mean"] for L in ("4", "12", "20", "28")]))
            mat_mean = float(np.mean([lyrs[L]["dose_curves"][mode]["rot_write_matched_dose"][alpha]["rot_over_nat"]["mean"] for L in ("4", "12", "20", "28")]))
            assert_half_ulp_token(nat_toks[idx], nat_mean, f"TableA2.3 {mod_k} {mode} a={alpha} nat KL")
            assert_half_ulp_token(raw_toks[idx], raw_mean, f"TableA2.3 {mod_k} {mode} a={alpha} raw rot/nat")
            assert_half_ulp_token(mat_toks[idx], mat_mean, f"TableA2.3 {mod_k} {mode} a={alpha} matched rot/nat")


@pytest.mark.skipif(
    not (PAPER_B.exists() and EXP4_JSON.exists()),
    reason="Paper B manuscript and/or v6_exp4_e1_intervention_identification.json not yet landed",
)
def test_paper_b_tables_3b_a1_a3_1_a3_2_a4_and_table4_parity() -> None:
    text = read_text(PAPER_B)
    e4 = load_json("results/v6/v6_exp4_e1_intervention_identification.json", strict_finite=True)
    p1 = load_json("results/v5/p1/p1_attn_frozen_killswitch.json", strict_finite=True)
    mods = e4["modules"]

    # --- Table A1 (11 checkpoints: max identity KL & exact 30/44 suffix-parity fallback count) ---
    a1_rows = extract_markdown_table(text, "Suffix Parity (`Pass / 4`)")
    assert len(a1_rows) == 11
    a1_spec = [
        ("olmo3", "stage1-step0"),
        ("olmo3", "stage1-step4000"),
        ("olmo3", "stage1-step28000"),
        ("olmo3", "stage1-step1413814"),
        ("pythia6.9b", "step0"),
        ("pythia6.9b", "step512"),
        ("pythia6.9b", "step2000"),
        ("pythia6.9b", "step143000"),
        ("pythia160m_bridge", "step512"),
        ("pythia160m_bridge", "step143000"),
        ("olmoe_bridge", "step1220000-tokens5117B"),
    ]
    total_checks = 0
    total_failed = 0
    for row, (mod_k, ck) in zip(a1_rows, a1_spec):
        cd = mods[mod_k]["by_checkpoint"][ck]
        if mod_k == "olmoe_bridge":
            # Compute max identity KL across all MoE scopes & layers
            id_kls = []
            for sc in cd["scopes_1l"].values():
                for ld in sc["layers"].values():
                    ics = ld["identity_controls"]
                    for ic in (ics.values() if isinstance(ics, dict) else ics):
                        id_kls.append(float(ic["kl_identity_control"]))
            for sc in cd["scopes_4l"].values():
                if "identity_control_4l" in sc:
                    id_kls.append(float(sc["identity_control_4l"]["kl_mean"]))
            max_id = max(id_kls)
            assert max_id < 1e-6
            sp_map = cd["suffix_parity_by_layer"]
            n_pass = sum(1 for v in sp_map.values() if bool(v.get("passed", False)))
            n_tot = len(sp_map)
        else:
            cs = cd["checkpoint_summary"]
            max_id = float(cs["max_identity_kl"])
            assert max_id < 1e-7
            n_pass = sum(1 for ld in cd["layers"].values() if bool(ld["suffix_parity"]["passed"]))
            n_tot = len(cd["layers"])
        total_checks += n_tot
        total_failed += (n_tot - n_pass)
        assert_half_ulp_token(row[4], max_id, f"TableA1 {mod_k} {ck} max_identity_kl")
        assert clean_md(row[5]).startswith(f"{n_pass}/{n_tot}"), f"TableA1 {mod_k} {ck}: expected {n_pass}/{n_tot} in {row[5]!r}"

    assert total_checks == 44 and total_failed == 30, f"Expected 30/44 suffix fallbacks, got {total_failed}/{total_checks}"

    # --- Table 3B (10 simultaneous 4L MoE-vs-Dense rows) ---
    t3b_rows = extract_markdown_table(text, "`1L` Matched Ref")
    assert len(t3b_rows) == 10
    olmoe = mods["olmoe_bridge"]["by_checkpoint"]["step1220000-tokens5117B"]
    o3_fin = mods["olmo3"]["by_checkpoint"]["stage1-step1413814"]
    p69_fin = mods["pythia6.9b"]["by_checkpoint"]["step143000"]

    t3b_spec = [
        ("olmoe", "IE_haar", "zero", "rot_FS_WriteEM"),
        ("olmoe", "IE_haar", "cond_mean", "rot_FS_WriteEM"),
        ("olmoe", "IE_fwht", "zero", "rot_FS_WriteEM"),
        ("olmoe", "IE_fwht", "cond_mean", "rot_FS_WriteEM"),
        ("olmoe", "LW_fwht", "zero", "rot_FS_WriteEM"),
        ("olmoe", "LW_fwht", "cond_mean", "rot_FS_WriteEM"),
        ("olmo3", None, "zero", "rot_FS_PostNormEM"),
        ("olmo3", None, "cond_mean", "rot_FS_PostNormEM"),
        ("pythia6.9b", None, "zero", "rot_FS_WriteEM"),
        ("pythia6.9b", None, "cond_mean", "rot_FS_WriteEM"),
    ]
    for row, (kind, scope, mode, prim_arm) in zip(t3b_rows, t3b_spec):
        if kind == "olmoe":
            arms4 = olmoe["scopes_4l"][scope]["modes"][mode]["arms"]
            ref1 = float(olmoe["scopes_1l"][scope]["summary_1l"][mode]["rot_FS_WriteEM"]["anova_layer_aware"]["MoL"]["point"])
        elif kind == "olmo3":
            arms4 = o3_fin["bridge_4l"]["modes"][mode]["arms"]
            ref1 = float(o3_fin["checkpoint_summary"]["modes"][mode]["arms"]["rot_FS_PostNormEM"]["anova_layer_aware"]["MoL"]["point"])
        else:
            arms4 = p69_fin["bridge_4l"]["modes"][mode]["arms"]
            ref1 = float(p69_fin["checkpoint_summary"]["modes"][mode]["arms"]["rot_FS_WriteEM"]["anova_layer_aware"]["MoL"]["point"])

        assert_half_ulp_token(row[2], float(arms4["rot_raw"]["anova_4l"]["point"]), f"Table3B {kind} {scope} {mode} raw")
        assert_half_ulp_token(row[3], float(arms4["rot_FS_ActEM"]["anova_4l"]["point"]), f"Table3B {kind} {scope} {mode} ActEM")
        assert_half_ulp_token(row[4], float(arms4["rot_FS_WriteEM"]["anova_4l"]["point"]), f"Table3B {kind} {scope} {mode} WriteEM")
        if kind == "olmo3":
            assert_half_ulp_token(row[5], float(arms4["rot_FS_PostNormEM"]["anova_4l"]["point"]), f"Table3B {kind} {mode} PostNormEM")
        ci = arms4[prim_arm]["anova_4l"]["ci95_satt"]
        lo_t, hi_t = _parse_bracket_list(row[6], 2)
        assert_half_ulp_token(lo_t, float(ci[0]), f"Table3B {kind} {scope} {mode} CI lo")
        assert_half_ulp_token(hi_t, float(ci[1]), f"Table3B {kind} {scope} {mode} CI hi")
        assert_half_ulp_token(row[7], ref1, f"Table3B {kind} {scope} {mode} 1L ref")

    # --- Table A3.1 (Pythia-160M 1L vs 4L bridge, 6 rows) ---
    a31_rows = extract_markdown_table(text, "`4L FS_WriteEM` (`95% CI`)")
    assert len(a31_rows) == 6
    p160 = mods["pythia160m_bridge"]["by_checkpoint"]
    a31_spec = [
        ("step512", "zero"),
        ("step512", "cond_mean"),
        ("step512", "uncond_mean"),
        ("step143000", "zero"),
        ("step143000", "cond_mean"),
        ("step143000", "uncond_mean"),
    ]
    for row, (ck, mode) in zip(a31_rows, a31_spec):
        a1 = p160[ck]["checkpoint_summary"]["modes"][mode]["arms"]
        a4 = p160[ck]["bridge_4l"]["modes"][mode]["arms"]

        for col_idx, rec, lbl in (
            (1, a1["rot_raw"]["anova_layer_aware"]["MoL"], "1L raw"),
            (2, a4["rot_raw"]["anova_4l"], "4L raw"),
            (5, a1["rot_FS_WriteEM"]["anova_layer_aware"]["MoL"], "1L WriteEM"),
            (6, a4["rot_FS_WriteEM"]["anova_4l"], "4L WriteEM"),
        ):
            pt_t, lo_t, hi_t = parse_val_and_ci_tokens(row[col_idx])
            assert_half_ulp_token(pt_t, float(rec["point"]), f"TableA3.1 {ck} {mode} {lbl} pt")
            assert_half_ulp_token(lo_t, float(rec["ci95_satt"][0]), f"TableA3.1 {ck} {mode} {lbl} lo")
            assert_half_ulp_token(hi_t, float(rec["ci95_satt"][1]), f"TableA3.1 {ck} {mode} {lbl} hi")

        assert_half_ulp_token(row[3], float(a1["rot_FS_ActEM"]["anova_layer_aware"]["MoL"]["point"]), f"TableA3.1 {ck} {mode} 1L ActEM")
        assert_half_ulp_token(row[4], float(a4["rot_FS_ActEM"]["anova_4l"]["point"]), f"TableA3.1 {ck} {mode} 4L ActEM")

    # --- Table A3.2 (OLMoE layerwise 1L table, 9 rows) ---
    a32_rows = extract_markdown_table(text, "`IE_fwht` ($K=3$, non-Haar) | `LW_fwht` ($K=3$, non-Haar)")
    assert len(a32_rows) == 9
    for ridx, (L, mode) in enumerate(
        (("2", "zero"), ("2", "cond_mean"), ("6", "zero"), ("6", "cond_mean"),
         ("10", "zero"), ("10", "cond_mean"), ("14", "zero"), ("14", "cond_mean"))
    ):
        row = a32_rows[ridx]
        for col_idx, scope in ((1, "IE_haar"), (2, "IE_fwht"), (3, "LW_fwht")):
            parts = [p.strip() for p in clean_md(row[col_idx]).split("→")]
            assert len(parts) == 2
            arms_l = olmoe["scopes_1l"][scope]["layers"][L]["modes"][mode]["arm_summaries"]
            assert_half_ulp_token(parts[0], float(arms_l["rot_raw"]["rot_over_nat"]["mean"]), f"TableA3.2 {scope} L{L} {mode} raw")
            assert_half_ulp_token(parts[1], float(arms_l["rot_FS_WriteEM"]["rot_over_nat"]["mean"]), f"TableA3.2 {scope} L{L} {mode} WriteEM")
    # Summary row (index 8): 1L MoL (zero / cond)
    srow = a32_rows[8]
    for col_idx, scope in ((1, "IE_haar"), (2, "IE_fwht"), (3, "LW_fwht")):
        z_part, c_part = parse_slash_tokens(srow[col_idx], 2)
        for part, mode in ((z_part, "zero"), (c_part, "cond_mean")):
            raw_t, w_t = [p.strip() for p in part.split("→")]
            s1 = olmoe["scopes_1l"][scope]["summary_1l"][mode]
            assert_half_ulp_token(raw_t, float(s1["rot_raw"]["anova_layer_aware"]["MoL"]["point"]), f"TableA3.2 MoL {scope} {mode} raw")
            assert_half_ulp_token(w_t, float(s1["rot_FS_WriteEM"]["anova_layer_aware"]["MoL"]["point"]), f"TableA3.2 MoL {scope} {mode} WriteEM")

    # --- Table A4 (Bounded 512-step kill-switch, 5 rows) ---
    a4_rows = extract_markdown_table(text, "Frozen Mean `rot/nat` (`KL_nat`, `Δ%NLL_nat`)")
    assert len(a4_rows) == 5
    full_by_step = {str(it["step"]): it for it in p1["arms"]["arm1_full"]["trajectory"]}
    froz_by_step = {str(it["step"]): it for it in p1["arms"]["arm2_attn_frozen"]["trajectory"]}
    steps = ("0", "64", "128", "256", "512")
    for row, st in zip(a4_rows, steps):
        assert clean_md(row[0]) == st
        f_d = full_by_step[st]
        z_d = froz_by_step[st]

        assert_half_ulp_token(row[1], float(f_d["val_loss"]), f"TableA4 step{st} full val_loss")
        assert_half_ulp_token(row[2], float(f_d["induction"]["max_head_score"]), f"TableA4 step{st} full ind")
        m_f = re.match(r"^([\d.]+)×\s*\(([\d.]+),\s*([+-]?[\d.]+)%\)$", clean_md(row[3]))
        assert m_f is not None, f"TableA4 step{st} full mean parse failed: {row[3]!r}"
        assert_half_ulp_token(m_f.group(1), float(f_d["ablation_922"]["mean_ablation"]["rot_over_nat_kl"]), f"TableA4 step{st} full mean ratio")
        assert_half_ulp_token(m_f.group(2), float(f_d["ablation_922"]["mean_ablation"]["native"]["kl"]), f"TableA4 step{st} full mean kl_nat")
        assert_half_ulp_token(m_f.group(3), float(f_d["ablation_922"]["mean_ablation"]["native"]["delta_pct_nll"]), f"TableA4 step{st} full mean d_nll")
        assert_half_ulp_token(row[4], float(f_d["ablation_922"]["zero_ablation"]["rot_over_nat_kl"]), f"TableA4 step{st} full zero ratio")

        assert_half_ulp_token(row[5], float(z_d["val_loss"]), f"TableA4 step{st} frozen val_loss")
        assert_half_ulp_token(row[6], float(z_d["induction"]["max_head_score"]), f"TableA4 step{st} frozen ind")
        m_z = re.match(r"^([\d.]+)×\s*\(([\d.]+),\s*([+-]?[\d.]+)%\)$", clean_md(row[7]))
        assert m_z is not None, f"TableA4 step{st} frozen mean parse failed: {row[7]!r}"
        assert_half_ulp_token(m_z.group(1), float(z_d["ablation_922"]["mean_ablation"]["rot_over_nat_kl"]), f"TableA4 step{st} frozen mean ratio")
        assert_half_ulp_token(m_z.group(2), float(z_d["ablation_922"]["mean_ablation"]["native"]["kl"]), f"TableA4 step{st} frozen mean kl_nat")
        assert_half_ulp_token(m_z.group(3), float(z_d["ablation_922"]["mean_ablation"]["native"]["delta_pct_nll"]), f"TableA4 step{st} frozen mean d_nll")
        assert_half_ulp_token(row[8], float(z_d["ablation_922"]["zero_ablation"]["rot_over_nat_kl"]), f"TableA4 step{st} frozen zero ratio")

    # --- Table 4 (5 same-metric KL stabilization rows — check exact values to half-ULP!) ---
    t4_rows = extract_markdown_table(text, "Before (Naive / Confounded KL Ratio)")
    assert len(t4_rows) == 5
    e2_pb = load_json("results/v5_2/v5_2_e2_domain_and_padding_bridge.json", strict_finite=True)["part_b_padding_factorial_bridge"]["base"]
    o3_s0_c = mods["olmo3"]["by_checkpoint"]["stage1-step0"]["checkpoint_summary"]["modes"]["cond_mean"]["arms"]
    o3_s4k_c = mods["olmo3"]["by_checkpoint"]["stage1-step4000"]["checkpoint_summary"]["modes"]["cond_mean"]["arms"]
    p160_f_4l = p160["step143000"]["bridge_4l"]["modes"]["cond_mean"]["arms"]
    olmoe_lw4 = olmoe["scopes_4l"]["LW_fwht"]["modes"]["zero"]["arms"]
    t4_expected = [
        (float(o3_s0_c["rot_raw"]["anova_layer_aware"]["MoL"]["point"]),
         float(o3_s0_c["rot_FS_PostNormEM"]["anova_layer_aware"]["MoL"]["point"])),
        (float(o3_s4k_c["rot_raw"]["anova_layer_aware"]["MoL"]["point"]),
         float(o3_s4k_c["rot_FS_PostNormEM"]["anova_layer_aware"]["MoL"]["point"])),
        (float(p160_f_4l["rot_raw"]["anova_4l"]["point"]),
         float(p160_f_4l["rot_FS_WriteEM"]["anova_4l"]["point"])),
        (float(e2_pb["factorial_2x2"]["f_cal_all_score_all"]["four_layer_mean"]["zero"]["ratio_of_means_rot_over_nat_kl"]["mean"]),
         float(e2_pb["arms"]["arm0_unpadded_clean"]["four_layer_mean"]["zero"]["ratio_of_means_rot_over_nat_kl"]["mean"])),
        (float(olmoe_lw4["rot_raw"]["anova_4l"]["point"]),
         float(olmoe_lw4["rot_FS_WriteEM"]["anova_4l"]["point"])),
    ]
    for ridx, (row, (bef_js, aft_js)) in enumerate(zip(t4_rows, t4_expected), start=1):
        bef_tok = re.match(r"^([\d.]+)×", clean_md(row[2]))
        aft_tok = re.match(r"^([\d.]+)×", clean_md(row[3]))
        assert bef_tok is not None and aft_tok is not None, f"Table4 row {ridx} parse failed: {row[2]!r} / {row[3]!r}"
        assert_half_ulp_token(bef_tok.group(1), bef_js, f"PaperB Table4 row {ridx} Before")
        assert_half_ulp_token(aft_tok.group(1), aft_js, f"PaperB Table4 row {ridx} After")

    # Verify banned wrong token-ratio claim '680x' is absent and exact '1,365.3' is present
    assert not re.search(r"\b680[×x]\b", text), "Paper B must not cite obsolete 680x token ratio"
    assert "1,365.3" in text, "Paper B must cite exact 1,365.3x kill-switch token budget ratio"
    assert "14/48" in text, "Paper B must cite exact 14/48 native NLL inversions"
    assert "0.649" not in text, "Paper B must round 0.6484913 strictly to 0.648 (not 0.649)"
