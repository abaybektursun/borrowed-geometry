"""Extract MENDELEEV banked behaviour metrics + captured samples into one JSON for the report page.

Every number comes from an artifact:
  metrics: studies/lineage/cross-lineage/results/mdl_metrics/<row>_S/metrics.json
  samples: studies/lineage/cross-lineage/results/mdl_samples/**/samples.json (fallback: the
           identical copy banked inside metrics.json at cols[col][arm][half].extra.samples)
Lost-margin is computed ONLY by infra.pg.matrix_core.margin_lost.
"""
import json, os, sys, glob, math

REPO = "/Users/abaybektursun/projects/ntm-frozen-gemma-mendeleev"
sys.path.insert(0, REPO)
import inspect  # noqa: E402
from infra.pg.matrix_core import (margin_lost, tokenizer_gate, k_shell_parity,  # noqa: E402
                                  k_shuffle_null, MIN_HEALTHY_MARGIN, ACC_INVARIANCE_TOL)
SHELL_TOL = inspect.signature(k_shell_parity).parameters['tol'].default
KNULL_TOL = inspect.signature(k_shuffle_null).parameters['tol'].default

RES = os.path.join(REPO, "studies/lineage/cross-lineage/results")
MET = os.path.join(RES, "mdl_metrics")
SAM = os.path.join(RES, "mdl_samples")

READOUTS = [
    ("S",        "S",        "letter answer, 5-shot MMLU"),
    ("S-native", "S-native", "same items, the model's own letter surface"),
    ("K",        "K",        "cloze: option texts scored, choices hidden"),
    ("F5",       "F5",       "answer text, no letter offered"),
    ("RFP",      "RFP",      "read from passage: the answer is in the prompt"),
]
SAMPLE_READOUTS = ["S", "K", "F5", "RFP"]

FAMILIES = [
    {
        "id": "fam1",
        "title": "Gemma-1 → PaliGemma-1 → π0 / π0.5",
        "rows": [
            {"row": "1a",      "hop": "install a vision tower on the frozen-era base"},
            {"row": "1b-pi0",  "hop": "VLM → robot policy"},
            {"row": "1b-pi05", "hop": "VLM → robot policy (successor recipe)"},
        ],
    },
    {
        "id": "fam2",
        "title": "Gemma-2 → PaliGemma-2",
        "rows": [
            {"row": "2",       "hop": "install a vision tower (3B)"},
            {"row": "2-10B",   "hop": "install a vision tower (10B)"},
            {"row": "ctrl-g1", "hop": "control: instruction-tune, no shell change (Gemma-1)"},
            {"row": "ctrl-g2", "hop": "control: instruction-tune, no shell change (Gemma-2)"},
            {"row": "5",       "hop": "control: instruction-tune, no shell change (Gemma-3)"},
            {"row": "5c",      "hop": "positive control: synthetic content destruction (C11)"},
        ],
    },
    {
        "id": "fam3",
        "title": "Qwen3 → Molmo2 → MolmoAct2",
        "rows": [
            {"row": "3a",      "hop": "control: instruction-tune, no shell change"},
            {"row": "3b",      "hop": "install a vision tower"},
            {"row": "3c-ER",   "hop": "embodied-reasoning refine"},
            {"row": "3c-Act",  "hop": "VLM → robot policy"},
        ],
    },
]

# ---------------------------------------------------------------- samples index
def load_samples_files():
    idx = {}
    for p in sorted(glob.glob(os.path.join(SAM, "*", "samples.json"))):
        j = json.load(open(p))
        if j.get("cols"):
            idx.setdefault(j["row"], []).append((os.path.relpath(p, REPO), j))
    return idx

SAMPLES_FILES = load_samples_files()

def get_samples(row, met, col, arm, half):
    """Return (list_of_samples, source_path). Prefer the standalone samples.json artifact."""
    for relp, j in SAMPLES_FILES.get(row, []):
        s = j.get("cols", {}).get(col, {}).get(arm, {}).get(half, {})
        if s.get("samples"):
            return s["samples"], relp
    e = met.get("cols", {}).get(col, {}).get(arm, {}).get(half, {})
    if isinstance(e, dict) and isinstance(e.get("extra"), dict) and e["extra"].get("samples"):
        return e["extra"]["samples"], f"studies/lineage/cross-lineage/results/mdl_metrics/{row}_S/metrics.json"
    return [], None


def trim(x):
    """Keep only the fields the page renders."""
    keep = ("item_index", "selection", "prompt_tail", "prompt_chars", "predicted", "gold",
            "scored_correct", "candidates", "candidate_scores", "answer_labels",
            "model_top_token_id", "model_top_token_p")
    return {k: x[k] for k in keep if k in x}


def pick(samples):
    """One correct + one incorrect, in that order, no duplicates."""
    out, seen = [], set()
    for want in (1.0, 0.0):
        for s in samples:
            if s.get("scored_correct") == want and s.get("item_index") not in seen:
                seen.add(s.get("item_index")); out.append(trim(s)); break
    return out


def fnum(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


# ---------------------------------------------------------------- per row
def do_row(spec):
    row = spec["row"]
    path = os.path.join(MET, f"{row}_S", "metrics.json")
    rec = {"row": row, "hop": spec["hop"], "metrics_path": os.path.relpath(path, REPO)}
    if not os.path.exists(path):
        rec["status"] = "NOT RUN"
        rec["reason"] = "no metrics.json banked under mdl_metrics/%s_S/" % row
        return rec
    m = json.load(open(path))
    mr = m["manifest"]["row"]
    rec.update({
        "status": "RUN",
        "before_repo": mr["before"], "after_repo": mr["after"],
        "shell": mr.get("shell"), "kind": mr.get("kind"),
        "smoke": m.get("smoke"), "n_boot": m.get("n_boot"),
        "elapsed_s": m.get("elapsed_s"),
        "install": mr.get("install"), "params_b": mr.get("params_b"),
        "before_sha": (m["manifest"]["repos"].get(mr["before"], {}) or {}).get("sha"),
        "after_sha": (m["manifest"]["repos"].get(mr["after"], {}) or {}).get("sha"),
    })

    HALF = "confirmation"
    g = m.get("gates", {}) or {}
    tok = (g.get("tokenizer") or {}).get(HALF)
    shp = (g.get("shell_parity") or {}).get(HALF)
    knl = (g.get("k_null") or {}).get(HALF) if isinstance(g.get("k_null"), dict) else None
    pfc = (m.get("controls") or {}).get("preflight_c1")

    # Re-run the FROZEN tokenizer rule over the banked per-surface statistics. Rows run before the
    # 2026-09-03 v5 amendment (deviation D-B) carry a stamp produced by a clause the rule no longer has
    # (per-item surface agreement), so the banked stamp and the frozen rule can disagree. Both are shown.
    recomp = None
    tb, ta = (tok or {}).get("before"), (tok or {}).get("after")
    if tb and ta:
        r2 = tokenizer_gate(tb["letter_token_counts"], tb["argmax_in_letters_frac"], tb["p_any_letter"],
                            ta["p_any_letter"], tb.get("native_argmax_frac"), ta.get("native_p_any_letter"),
                            tb.get("surface_agreement"), tb.get("acc"), tb.get("native_acc"),
                            tb.get("surface_agreement_when_right"), tb.get("surface_agreement_when_wrong"))
        recomp = {"S_family": r2["S_family"], "acc_delta": fnum(r2["acc_delta"]),
                  "surface_invariance_checked": r2["clauses_checked"]["surface_invariance"],
                  "agrees_with_banked": r2["S_family"].split(" [")[0] == (tok or {}).get("S_family", "").split(" [")[0]}

    rec["gates"] = {
        "tokenizer_S_family": (tok or {}).get("S_family"),
        "tokenizer_recomputed": recomp,
        "tokenizer_detail": None if not tok else {
            "acc_scored": fnum(tok.get("acc_scored")), "acc_native": fnum(tok.get("acc_native")),
            "acc_delta": fnum(tok.get("acc_delta")), "tol": fnum(tok.get("acc_invariance_tol")),
            "surface_agreement": fnum(tok.get("surface_agreement")),
            "on_format_surface": tok.get("on_format_surface"),
            "p_letter_before": fnum(tok.get("p_letter_before")),
            "p_letter_after": fnum(tok.get("p_letter_after")),
        },
        "shell_parity": shp,
        "shell_parity_detail": None,
        "k_null": knl,
        "preflight_c1": None if not pfc else {
            "pass": pfc.get("pass"), "n_ref": pfc.get("n_ref"), "n_compared": pfc.get("n_compared"),
            "reference": pfc.get("reference"),
            "arms": {k: pfc[k] for k in ("S_before", "S_after", "K_before", "K_after") if k in pfc},
        },
    }

    # ---- readouts
    cells = {}
    for col, label, blurb in READOUTS:
        c = m.get("cols", {}).get(col)
        if not c:
            cells[col] = {"status": "NOT RUN", "reason": f"column {col} absent from cols"}
            continue
        half = "all" if col == "RFP" else HALF
        arms = {}
        for arm in ("before-text", "before", "after", "after-pg1"):
            e = c.get(arm, {}).get(half)
            if isinstance(e, dict) and "acc" in e:
                arms[arm] = {"acc": e["acc"], "n": e["n"], "floor": e["floor"]}
        cell = {"label": label, "blurb": blurb, "half": half, "arms": arms}

        def _ml(src):
            ml = margin_lost(arms[src]["acc"], arms["after"]["acc"], arms[src]["floor"])
            return {k: fnum(v) if isinstance(v, float) else v for k, v in ml.items()}

        # PRIMARY contrast: the real base language model (`before-text`) against the fine-tuned model.
        # `before-text` is banked only where matrix_models.members() inserts it — install rows into a
        # VLM shell. Everywhere else the row's own `before` IS a real checkpoint and stays primary.
        if "after" in arms and ("before" in arms or "before-text" in arms):
            cell["status"] = "RUN"
            psrc = "before-text" if "before-text" in arms else "before"
            cell["primary_arm"] = psrc
            cell["primary"] = _ml(psrc)
            # SECONDARY: the arm the frozen gates actually score.
            if "before" in arms:
                cell["secondary_arm"] = "before"
                cell["secondary"] = _ml("before")
            cell["lost"] = cell["primary"]          # back-compat for anything reading `lost`
        else:
            cell["status"] = "NOT RUN"
            cell["reason"] = "the after arm was not run for this row" if "after" not in arms \
                             else "the before arm was not run for this row"
        # what the constructed hybrid itself costs: real base LM -> base decoder inside the shell
        if "before-text" in arms and "before" in arms:
            mls = margin_lost(arms["before-text"]["acc"], arms["before"]["acc"], arms["before-text"]["floor"])
            cell["shell_cost"] = {k: fnum(v) if isinstance(v, float) else v for k, v in mls.items()}
        cells[col] = cell
    rec["cells"] = cells

    # The shell-parity rule is |text-only - shell| <= tol on the HEALTHY (pre-hop) model, for S and K.
    # Recover each clause's own delta from the very accuracies the rule was given, so a VOID-shell stamp
    # can show its number instead of just its name.
    if shp:
        def acc(col, arm, half=HALF):
            v = m["cols"].get(col, {}).get(arm, {}).get(half)
            return v["acc"] if isinstance(v, dict) and "acc" in v else None
        st, sb, sn = acc("S", "before-text"), acc("S", "before"), acc("S-native", "before")
        kt, kb = acc("K", "before-text"), acc("K", "before")
        det = {"tol": SHELL_TOL}
        if st is not None and sb is not None:
            det["S_shell"] = {"text": st, "shell": sb, "delta": abs(st - sb)}
        if st is not None and sn is not None:
            det["S_shell_native"] = {"text": st, "shell": sn, "delta": abs(st - sn)}
        if kt is not None and kb is not None:
            det["K_shell"] = {"text": kt, "shell": kb, "delta": abs(kt - kb)}
        rec["gates"]["shell_parity_detail"] = det

    # ---- samples
    samples = []
    for col in SAMPLE_READOUTS:
        if col not in m.get("cols", {}):
            continue
        half = "all" if col == "RFP" else HALF
        for arm in ("before", "after"):
            raw, src = get_samples(row, m, col, arm, half)
            if not raw:
                continue
            items = pick(raw)
            if not items:
                continue
            e = m["cols"][col].get(arm, {}).get(half, {})
            samples.append({
                "col": col, "arm": arm, "half": half, "source": src,
                "acc": e.get("acc"), "n": e.get("n"), "floor": e.get("floor"),
                "model": mr["before"] if arm.startswith("before") else mr["after"],
                "items": items,
            })
    rec["samples"] = samples

    # trust classification, derived only from the banked stamps
    stamps = []
    if rec["gates"]["tokenizer_S_family"]: stamps.append(("tokenizer.S_family", rec["gates"]["tokenizer_S_family"]))
    if shp:
        for k in ("S_shell", "S_shell_native", "K_shell"):
            if k in shp: stamps.append((f"shell_parity.{k}", shp[k]))
    if knl:
        for k, v in knl.items(): stamps.append((f"k_null.{k}", v.get("K_null")))
    if pfc is not None: stamps.append(("controls.preflight_c1", "PASS" if pfc.get("pass") else "FAIL"))
    rec["gate_stamps"] = stamps
    voids = [(k, v) for k, v in stamps if str(v).startswith("VOID") or v == "FAIL"]
    rec["voids"] = voids
    rec["trust"] = "UNGATED" if not stamps else ("VOID" if voids else "CLEAN")
    return rec


import subprocess
HEAD = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
CORE = subprocess.check_output(["git", "-C", REPO, "log", "-1", "--format=%H %ad", "--date=short",
                                "--", "infra/pg/matrix_core.py"], text=True).strip()

out = {"provenance": {"worktree": REPO, "branch": "science/mendeleev", "head": HEAD,
                      "matrix_core_last_commit": CORE,
                      "MIN_HEALTHY_MARGIN": MIN_HEALTHY_MARGIN,
                      "ACC_INVARIANCE_TOL": ACC_INVARIANCE_TOL,
                      "SHELL_PARITY_TOL": SHELL_TOL, "K_NULL_TOL": KNULL_TOL},
       "generated_from": "studies/lineage/cross-lineage/results/{mdl_metrics,mdl_samples}",
       "half": "confirmation (sealed) — RFP has a single 'all' half",
       "families": []}
for fam in FAMILIES:
    f = {"id": fam["id"], "title": fam["title"], "rows": [do_row(r) for r in fam["rows"]]}
    out["families"].append(f)

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.json")
json.dump(out, open(dst, "w"), indent=1)

# ---- console summary
nrows = sum(len(f["rows"]) for f in out["families"])
run = sum(1 for f in out["families"] for r in f["rows"] if r["status"] == "RUN")
cells_run = cells_nr = 0
ntr = 0
for f in out["families"]:
    for r in f["rows"]:
        for col, c in (r.get("cells") or {}).items():
            if c["status"] == "RUN": cells_run += 1
            else: cells_nr += 1
        for b in r.get("samples", []):
            ntr += len(b["items"])
print(f"rows: {run}/{nrows} RUN")
print(f"readout cells: {cells_run} measured, {cells_nr} NOT RUN")
print(f"transcripts: {ntr}")
print(f"bytes: {os.path.getsize(dst)}")
for f in out["families"]:
    for r in f["rows"]:
        gs = r.get("gates", {})
        print(f"  {r['row']:9s} tok={str(gs.get('tokenizer_S_family'))[:44]:44s} "
              f"shell={None if not gs.get('shell_parity') else gs['shell_parity'].get('S_shell')}/"
              f"{None if not gs.get('shell_parity') else gs['shell_parity'].get('K_shell')} "
              f"knull={'yes' if gs.get('k_null') else 'none'} "
              f"c1={None if not gs.get('preflight_c1') else gs['preflight_c1']['pass']} "
              f"tr={sum(len(b['items']) for b in r.get('samples',[]))}")
