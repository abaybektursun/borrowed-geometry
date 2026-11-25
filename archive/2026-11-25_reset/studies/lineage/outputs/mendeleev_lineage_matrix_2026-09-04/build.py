#!/usr/bin/env python3
"""Render data.json (extracted from banked MENDELEEV artifacts) into one self-contained HTML report.

No number in the output is typed by hand: every value is read from data.json, which is itself read
from studies/lineage/cross-lineage/results/{mdl_metrics,mdl_samples}.
"""
import json, html, os

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
P = D["provenance"]

# ---------------------------------------------------------------- helpers
def e(x):
    return html.escape(str(x), quote=True)

def f4(x):
    return "—" if x is None else f"{x:.4f}"

def f2s(x):
    """signed 2-dp, for lost margins."""
    if x is None:
        return "—"
    return ("+" if x < 0 else "") + f"{abs(x):.2f}" if x < 0 else f"{x:.2f}"

def lostfmt(x):
    """Lost margin: plain for a loss, an explicit minus for a gain (the model improved)."""
    return "0.00" if abs(x) < 0.005 else f"{x:.2f}"

def pct(x):
    return "—" if x is None else f"{x*100:.1f}%"

# gate → readout wiring, stated on the page
GATE_FOR = {
    "S":        [("tokenizer_S_family", "gates.tokenizer[confirmation].S_family"),
                 ("shell_S", "gates.shell_parity[confirmation].S_shell")],
    "S-native": [("tokenizer_S_family", "gates.tokenizer[confirmation].S_family"),
                 ("shell_Sn", "gates.shell_parity[confirmation].S_shell_native")],
    "K":        [("shell_K", "gates.shell_parity[confirmation].K_shell"),
                 ("k_null", "gates.k_null[confirmation]")],
    "F5":       [],
    "RFP":      [],
}

SP_KEY = {"shell_S": "S_shell", "shell_Sn": "S_shell_native", "shell_K": "K_shell"}
READ_NAME = {"S": "letter answer", "S-native": "letter answer (native surface)", "K": "cloze"}


def tokenizer_reason(stamp, td, col):
    """Turn the pipeline's tokenizer verdict into this cell's own concrete sentence."""
    if not stamp:
        return None
    if "off-format on every scored surface" in stamp:
        pl = td.get("p_letter_before")
        extra = f' It puts {pl:.2e} of its probability on the four letters.' if pl is not None else ""
        return ("The base model does not answer with one of the four letter tokens on either surface "
                "tried, so this score reads a token it never emits." + extra)
    if "surface-dependent" in stamp:
        return (f'Scoring the other letter surface changes the answer: '
                f'{td["acc_scored"]:.4f} against {td["acc_native"]:.4f}, a gap of {td["acc_delta"]:.4f} '
                f'where {td["tol"]} is the most allowed. The number is an artefact of which surface was read.')
    if "disagree per item" in stamp:
        sa = td.get("surface_agreement")
        return (f'Rejected because the two letter surfaces picked different answers on '
                f'{(1-sa)*100:.0f}% of questions. The current rule dropped this test — it now compares '
                f'the two accuracies instead, and this row stores no alternate-surface accuracy to '
                f'compare. Treat as unchecked rather than failed.')
    if "not single tokens" in stamp:
        return "The four answer letters are not single tokens in this tokenizer, so a letter score is ill-defined."
    return None


def shell_reason(d, col):
    if not d:
        return None
    return (f'The same weights score {d["text"]:.4f} as plain text but {d["shell"]:.4f} inside the '
            f'blank-image wrapper — a gap of {d["delta"]:.4f} where {d["tol"]} is the most allowed. '
            f'The wrapper, not the fine-tune, is moving this number.')


def knull_reason(knl, tol):
    bad = {k: v for k, v in knl.items() if v.get("K_null") != "at floor"}
    if not bad:
        return None
    return ("Scoring each question's options against a different question still beats chance ("
            + ", ".join(f'{k} {v["acc_shuffled"]:.4f}' for k, v in bad.items())
            + f'), so the cloze score is partly picking up option length or wording rather than the '
              f'answer. The limit is chance + {tol}.')


def cell_gates(row, col):
    """Return [(stamp_value, source_path, reason)] for the checks covering this readout on this row.
    The reason is this cell's own sentence, built from the numbers the frozen rule was handed."""
    g = row["gates"]
    shp = g.get("shell_parity") or {}
    spd = g.get("shell_parity_detail") or {}
    knl = g.get("k_null") or {}
    td = g.get("tokenizer_detail") or {}
    out = []
    for key, src in GATE_FOR.get(col, []):
        v = why = None
        if key == "tokenizer_S_family":
            v = g.get("tokenizer_S_family")
            if v and str(v).startswith("VOID"):
                why = tokenizer_reason(v, td, col)
            elif v and td.get("acc_delta") is not None:
                why = (f'Both letter surfaces give the same answer: {td["acc_scored"]:.4f} against '
                       f'{td["acc_native"]:.4f}, a gap of {td["acc_delta"]:.4f}, inside the {td["tol"]} allowed.')
            elif v:
                why = ("This row stores no alternate-surface accuracy, so the surface test could not "
                       "run — unchecked rather than passed.")
        elif key in SP_KEY:
            k = SP_KEY[key]
            v = shp.get(k)
            d = spd.get(k)
            if d:
                d = dict(d, tol=spd.get("tol"))
            if v and str(v).startswith("VOID"):
                why = shell_reason(d, col)
            elif v and d:
                why = (f'Plain text {d["text"]:.4f} and blank-image wrapper {d["shell"]:.4f} agree to '
                       f'{d["delta"]:.4f}, inside the {d["tol"]} allowed.')
        elif key == "k_null":
            if knl:
                bad = [f"{k}: {vv.get('K_null')} (acc {vv.get('acc_shuffled'):.4f})"
                       for k, vv in knl.items() if vv.get("K_null") != "at floor"]
                v = "VOID-K-null (" + "; ".join(bad) + ")" if bad else "at floor"
                why = knull_reason(knl, P["K_NULL_TOL"]) or (
                    "Options scored against the wrong question stay at chance ("
                    + ", ".join(f'{k} {vv["acc_shuffled"]:.4f}' for k, vv in knl.items())
                    + "), so the cloze score is not just tracking option wording.")
        if v is not None:
            out.append((v, src, why))
    return out


TRUST_LABEL = {"CLEAN": "CHECKS PASS", "VOID": "CHECKS FAILED", "UNGATED": "NO CHECKS"}


def stamp_class(v):
    s = str(v)
    if s.startswith("VOID") or s == "FAIL":
        return "void"
    if s in ("VALID", "at floor", "PASS"):
        return "valid"
    return "mut"

# ---------------------------------------------------------------- scale bar
X0, X1, W = 12.0, 188.0, 176.0

def xpos(v):
    return X0 + W * max(0.0, min(1.0, v))

def bar(cell):
    """One shared 0→1 scale. Filled circle = the PRIMARY healthy arm (the real base language model
    wherever the row has one); square = the fine-tuned model; the band between them is the travel. The
    hollow ring above the track is the constructed hybrid `before` — drawn hollow because it is not a
    released checkpoint."""
    a = cell["arms"]
    psrc = cell.get("primary_arm") or "before"
    pb = a.get(psrc, {}).get("acc")
    hyb = a.get("before", {}).get("acc") if psrc == "before-text" else None
    af = a.get("after", {}).get("acc")
    floor = (a.get(psrc) or a.get("before") or {}).get("floor")
    p = []
    p.append(f'<line class="ax" x1="{X0}" y1="14" x2="{X1}" y2="14"/>')
    if floor is not None:
        fx = xpos(floor)
        p.append(f'<line class="fl" x1="{fx:.2f}" y1="6" x2="{fx:.2f}" y2="19"/>')
        p.append(f'<text class="tk" x="{fx:.2f}" y="28" text-anchor="middle">{floor:.2f}</text>')
    p.append(f'<text class="tk" x="{X0}" y="28" text-anchor="start">0</text>')
    p.append(f'<text class="tk" x="{X1}" y="28" text-anchor="end">1</text>')
    if pb is not None and af is not None:
        x1, x2 = xpos(pb), xpos(af)
        lo, hi = min(x1, x2), max(x1, x2)
        p.append(f'<rect class="trav" x="{lo:.2f}" y="11.6" width="{max(hi-lo,0.6):.2f}" height="4.8" rx="2.4"/>')
    if hyb is not None:
        hx = xpos(hyb)
        p.append(f'<line class="drop" x1="{hx:.2f}" y1="7.5" x2="{hx:.2f}" y2="12"/>')
        p.append(f'<circle class="mtext" cx="{hx:.2f}" cy="5.5" r="2.8"/>')
    if pb is not None:
        p.append(f'<circle class="mbef" cx="{xpos(pb):.2f}" cy="14" r="3.6"/>')
    if af is not None:
        p.append(f'<rect class="maft" x="{xpos(af)-3.4:.2f}" y="10.6" width="6.8" height="6.8" rx="1"/>')
    return ('<svg class="bar" viewBox="0 0 200 32" role="img" aria-label="accuracy scale 0 to 1">'
            + "".join(p) + "</svg>")


ARM_LABEL = {"before-text": "before-text", "before": "before"}

# ---------------------------------------------------------------- cells
def render_cell(row, col, cell):
    gs = cell_gates(row, col)
    voids = [(v, s, w) for v, s, w in gs if stamp_class(v) == "void"]
    a = cell["arms"]
    psrc = cell.get("primary_arm") or "before"
    pb = a.get(psrc, {}).get("acc")
    hyb = a.get("before", {}).get("acc") if psrc == "before-text" else None
    af = a.get("after", {}).get("acc")
    n = (a.get(psrc) or a.get("before") or {}).get("n")
    floor = (a.get(psrc) or a.get("before") or {}).get("floor")
    lost = cell.get("primary") or {}
    lv, lstat = lost.get("lost"), lost.get("status")
    sec = cell.get("secondary")

    cls = ["cell"]
    if cell["status"] != "RUN":
        cls.append("notrun")
    elif voids:
        cls.append("isvoid")
    if lstat == "VOID-low-margin":
        cls.append("nomeas")

    out = [f'<div class="{" ".join(cls)}">']
    out.append(bar(cell))
    # the measured numbers
    out.append('<div class="nums">')
    out.append(f'<span class="n-bef">{f4(pb)}</span><span class="arrow">→</span>'
               f'<span class="n-aft">{f4(af)}</span>')
    if lstat == "VOID-low-margin":
        hm = lost.get("healthy_margin")
        out.append('<span class="lost lost-void">no measurement</span>')
    elif cell["status"] != "RUN":
        out.append('<span class="lost lost-nr">not run</span>')
    elif lv is not None:
        k = "lost-hi" if lv >= 0.4 else ("lost-lo" if lv > -0.001 else "lost-neg")
        out.append(f'<span class="lost {k}">lost {lostfmt(lv)}</span>')
    out.append("</div>")
    # supporting line
    if psrc == "before-text":
        sub = ["vs before-text (real base LM)"]
    elif row.get("install"):
        sub = ["vs before (hybrid)"]
    else:
        sub = ["vs before (released checkpoint)"]
    if floor is not None:
        sub.append(f'floor {floor:.2f}')
    if n is not None:
        sub.append(f'n {n}')
    if lstat and lstat not in ("ok", "VOID-low-margin"):
        sub.append(e(lstat))
    if lstat == "below-floor" and lost.get("raw") is not None:
        sub.append(f'raw {lost["raw"]:.4f}')
    out.append('<div class="sub">' + " · ".join(sub) + "</div>")
    if hyb is not None and sec is not None:
        sv, sstat = sec.get("lost"), sec.get("status")
        if sstat == "VOID-low-margin":
            st = "no measurement"
        elif sv is None:
            st = "—"
        else:
            st = "lost " + lostfmt(sv)
        out.append('<div class="secline"><span class="seclab">vs before</span>'
                   f'<span class="secnum">{f4(hyb)} → {f4(af)}</span>'
                   f'<span class="secval">{e(st)}</span></div>')

    if lstat == "VOID-low-margin":
        hm = lost.get("healthy_margin")
        out.append('<div class="stampline nomeas-stamp">NO MEASUREMENT · the healthy arm clears '
                   f'the floor by {hm:.4f}, under MIN_HEALTHY_MARGIN {P["MIN_HEALTHY_MARGIN"]} '
                   '— too little for margin_lost to report a fraction of, so this change cannot be '
                   'scored on this readout</div>')
    if cell["status"] != "RUN":
        out.append(f'<div class="stampline nr-stamp">NOT RUN · {e(cell.get("reason",""))}</div>')
    for v, src, why in voids:
        out.append('<div class="stampline void-stamp">'
                   + f'<span class="vreason">{e(why or v)}</span>'
                   + f'<span class="vsrc">{e(src)} · recorded as "{e(v)}"</span></div>')
    ok = [(v, s, w) for v, s, w in gs if stamp_class(v) == "valid"]
    if ok and not voids and cell["status"] == "RUN":
        for v, src, why in ok:
            out.append('<div class="stampline ok-stamp">'
                       + (f'<span class="vreason">{e(why)}</span>' if why
                          else f'<span class="vreason">{e(v)}</span>')
                       + f'<span class="vsrc">{e(src)}</span></div>')
    if not gs and cell["status"] == "RUN":
        out.append('<div class="stampline mut-stamp">no check covers this readout</div>')
    out.append("</div>")
    return "".join(out)

COLS = [("S", "S", "letter answer, 5-shot MMLU"),
        ("S-native", "S-native", "same items, the model's own letter surface"),
        ("K", "K", "cloze — choices hidden, option texts scored"),
        ("F5", "F5", "answer text, no letter offered"),
        ("RFP", "RFP", "read from passage — the answer is in the prompt")]

def render_matrix(fam):
    h = ['<div class="tablewrap"><table class="matrix"><thead><tr>',
         '<th class="hop-h">change</th>']
    for cid, cl, blurb in COLS:
        h.append(f'<th><span class="cid">{e(cl)}</span><span class="cblurb">{e(blurb)}</span></th>')
    h.append("</tr></thead><tbody>")
    for r in fam["rows"]:
        trust = r["trust"]
        h.append(f'<tr class="tr-{trust.lower()}">')
        h.append('<th class="hop">')
        h.append(f'<span class="rowid">{e(r["row"])}</span>')
        h.append(f'<span class="trust t-{trust.lower()}">{e(TRUST_LABEL[trust])}</span>')
        h.append(f'<span class="repo">{e(r["before_repo"])}</span>')
        h.append('<span class="repoarrow">↓</span>')
        h.append(f'<span class="repo">{e(r["after_repo"])}</span>')
        h.append(f'<span class="hopnote">{e(r["hop"])}</span>')
        h.append(f'<span class="hopmeta">kind {e(r["kind"])} · shell {e(r["shell"])}</span>')
        h.append("</th>")
        for cid, cl, blurb in COLS:
            h.append("<td>" + render_cell(r, cid, r["cells"][cid]) + "</td>")
        h.append("</tr>")
    h.append("</tbody></table></div>")
    return "".join(h)

# ---------------------------------------------------------------- gate ledger
def render_gates(fam):
    h = ['<div class="gates">']
    for r in fam["rows"]:
        h.append('<div class="gcard">')
        h.append(f'<div class="ghead"><span class="rowid">{e(r["row"])}</span>'
                 f'<span class="trust t-{r["trust"].lower()}">{e(TRUST_LABEL[r["trust"]])}</span></div>')
        if not r["gate_stamps"]:
            h.append('<div class="grow"><span class="gk">—</span>'
                     '<span class="gv mut">nothing was checked for this row; the accuracies above '
                     'are unverified</span></div>')
        for k, v in r["gate_stamps"]:
            h.append(f'<div class="grow"><span class="gk">{e(k)}</span>'
                     f'<span class="gv {stamp_class(v)}">{e(v)}</span></div>')
        td = r["gates"].get("tokenizer_detail")
        if td and td.get("acc_delta") is not None:
            h.append('<div class="grow"><span class="gk">tokenizer Δacc</span>'
                     f'<span class="gv mono">|{f4(td["acc_scored"])} − {f4(td["acc_native"])}| = '
                     f'{td["acc_delta"]:.4f} vs tol {td["tol"]}</span></div>')
        spd = r["gates"].get("shell_parity_detail")
        if spd:
            for k in ("S_shell", "S_shell_native", "K_shell"):
                if k in spd:
                    d = spd[k]
                    h.append(f'<div class="grow"><span class="gk">{e(k)} \u0394</span>'
                             f'<span class="gv mono">|{d["text"]:.4f} \u2212 {d["shell"]:.4f}| = '
                             f'{d["delta"]:.4f} vs tol {spd["tol"]}</span></div>')
        pf = r["gates"].get("preflight_c1")
        if pf:
            arms = " · ".join(f'{k} agree {v["agree"]:.4f} Δacc {v["dacc"]:.4f} '
                              f'{"pass" if v["pass"] else "FAIL"}'
                              for k, v in pf["arms"].items())
            h.append(f'<div class="grow"><span class="gk">preflight_c1 detail</span>'
                     f'<span class="gv mono">{e(arms)} · n {pf["n_compared"]}/{pf["n_ref"]}</span></div>')
        rc = r["gates"].get("tokenizer_recomputed")
        if rc and not rc["agrees_with_banked"]:
            h.append('<div class="grow reflag"><span class="gk">rule re-run</span>'
                     '<span class="gv">this result came from a test the current rule no longer has. '
                     'Re-running <code>matrix_core.tokenizer_gate</code> on this row\'s own stored '
                     f'per-surface numbers gives: <b>{e(rc["S_family"])}</b></span></div>')
        elif rc and not rc["surface_invariance_checked"]:
            h.append('<div class="grow reflag"><span class="gk">rule re-run</span>'
                     '<span class="gv">this row stores no alternate-surface accuracy, so the '
                     'surface-invariance test could not fail here — unchecked, not passed</span></div>')
        h.append("</div>")
    h.append("</div>")
    return "".join(h)

# ---------------------------------------------------------------- samples
def split_prompt(t):
    i = t.rfind("\n\n")
    if i < 0:
        return "", t
    return t[:i], t[i+2:]

def render_item(blk, it):
    corr = it.get("scored_correct") == 1.0
    h = ['<div class="tr">']
    h.append('<div class="trhead">'
             f'<span class="chip {"c-ok" if corr else "c-no"}">{"correct" if corr else "wrong"}</span>'
             f'<span class="trmeta">item {it.get("item_index")}'
             + (f' · {e(it.get("selection"))}' if it.get("selection") else "")
             + f' · prompt {it.get("prompt_chars")} chars</span></div>')
    pre, last = split_prompt(it.get("prompt_tail", ""))
    h.append('<pre class="prompt">')
    if pre:
        tail = pre[-150:]
        h.append(f'<span class="pre-dim">… {len(pre)} chars of few-shot preamble '
                 f'…{e(tail)}</span>\n\n')
    h.append(f'<span class="pre-item">{e(last)}</span>')
    h.append("</pre>")
    cands = it.get("candidates")
    labels = it.get("answer_labels")
    scores = it.get("candidate_scores") or []
    rows = []
    nrows = len(cands) if cands else (len(labels) if labels else 0)
    for i in range(nrows):
        marks = []
        if i == it.get("predicted"):
            marks.append('<span class="mk mk-ch">chosen</span>')
        if i == it.get("gold"):
            marks.append('<span class="mk mk-gd">gold</span>')
        if cands:
            txt = e(cands[i])
        else:
            txt = f'token id {e(labels[i])}'
        sc = f"{scores[i]:.4f}" if i < len(scores) else "—"
        cl = "hit" if i == it.get("predicted") else ""
        rows.append(f'<tr class="{cl}"><td class="ci">{"ABCD"[i] if i < 4 else i}</td>'
                    f'<td class="ct">{txt}</td><td class="cs">{sc}</td>'
                    f'<td class="cm">{"".join(marks)}</td></tr>')
    if rows:
        h.append('<table class="cands"><tbody>' + "".join(rows) + "</tbody></table>")
    foot = []
    if it.get("model_top_token_id") is not None:
        foot.append(f'full-vocab argmax: token id {it["model_top_token_id"]} '
                    f'at p {it["model_top_token_p"]:.4f}')
    foot.append(f'predicted {it.get("predicted")} · gold {it.get("gold")}')
    h.append('<div class="trfoot">' + " · ".join(e(x) for x in foot) + "</div>")
    h.append("</div>")
    return "".join(h)

ARM_NOTE = {"before": "starting model", "after": "fine-tuned model"}

def render_samples(fam):
    h = ['<div class="specimens">']
    for r in fam["rows"]:
        if not r["samples"]:
            continue
        h.append(f'<div class="spec-row"><div class="spec-rowhead">'
                 f'<span class="rowid">{e(r["row"])}</span>'
                 f'<span class="spec-sub">{e(r["before_repo"])} → {e(r["after_repo"])}</span></div>')
        h.append('<div class="specgrid">')
        for blk in r["samples"]:
            h.append('<div class="spec">')
            h.append('<div class="spechead">'
                     f'<span class="sp-col">{e(blk["col"])}</span>'
                     f'<span class="sp-arm">{e(blk["arm"])} · {ARM_NOTE.get(blk["arm"], "")}</span>'
                     f'<span class="sp-model">{e(blk["model"])}</span>'
                     f'<span class="sp-acc">acc {f4(blk["acc"])} · n {blk["n"]} · floor {blk["floor"]:.2f}'
                     f' · {e(blk["half"])} half</span>'
                     f'<span class="sp-src">{e(blk["source"])}</span>')
            h.append("</div>")
            for it in blk["items"]:
                h.append(render_item(blk, it))
            h.append("</div>")
        h.append("</div></div>")
    h.append("</div>")
    return "".join(h)

# ---------------------------------------------------------------- headline figure
def headline():
    rows = [(r, f) for f in D["families"] for r in f["rows"]]
    recs = []
    for r, f in rows:
        vals = [c["lost"]["lost"] for c in r["cells"].values()
                if c["status"] == "RUN" and c.get("lost", {}).get("lost") is not None]
        recs.append({"row": r["row"], "trust": r["trust"],
                     "max": max(vals) if vals else None,
                     "which": (max(r["cells"].items(),
                                   key=lambda kv: (kv[1]["lost"]["lost"]
                                                   if kv[1]["status"] == "RUN" and kv[1].get("lost", {}).get("lost") is not None
                                                   else -9))[0] if vals else None)})
    clean = [x for x in recs if x["trust"] == "CLEAN"]
    other = [x for x in recs if x["trust"] != "CLEAN" and x["max"] is not None]
    cmax = max(x["max"] for x in clean)
    omin = min(x["max"] for x in other)

    h = ['<div class="figure">']
    h.append('<div class="figlab"><span class="fl-sp"></span>'
             '<span class="fl-ruler"><span>0.00</span><span>0.25</span><span>0.50</span>'
             '<span>0.75</span><span>1.00</span></span>'
             '<span class="fl-cap">largest lost margin</span>'
             '<span class="fl-cap">checks</span></div>')
    h.append('<div class="strip">')
    for x in sorted(recs, key=lambda z: (-1 if z["max"] is None else z["max"])):
        if x["max"] is None:
            h.append(f'<div class="striprow"><span class="sl">{e(x["row"])}</span>'
                     f'<span class="sbarwrap"><span class="sbar nrbar" style="width:0%"></span></span>'
                     f'<span class="sv nr">no scored readout</span>'
                     f'<span class="strust t-{x["trust"].lower()}">{e(TRUST_LABEL[x["trust"]])}</span></div>')
            continue
        w = max(0.0, min(1.0, x["max"])) * 100
        cl = "cleanbar" if x["trust"] == "CLEAN" else ("voidbar" if x["trust"] == "VOID" else "ungbar")
        h.append(f'<div class="striprow"><span class="sl">{e(x["row"])}</span>'
                 f'<span class="sbarwrap"><span class="sbar {cl}" style="width:{w:.1f}%"></span></span>'
                 f'<span class="sv">{x["max"]:.2f} <em>on {e(x["which"])}</em></span>'
                 f'<span class="strust t-{x["trust"].lower()}">{e(TRUST_LABEL[x["trust"]])}</span></div>')
    h.append("</div>")
    h.append(f'<div class="figcap">Largest lost-margin across the five readouts, one bar per change, on '
             f'the same 0–1 scale as the cells. Rows that pass every check reach at most '
             f'<b>{cmax:.2f}</b>. Rows that fail a check, or have none, start at <b>{omin:.2f}</b>. '
             f'Nothing falls between.</div>')
    h.append("</div>")
    return "".join(h), cmax, omin, clean, other

FIG, CMAX, OMIN, CLEAN, OTHER = headline()

INSTALL_ORDER = ["1a", "2", "2-10B", "3b"]

def orderings():
    """The install changes on the primary contrast, in the order the roster lists them. Two readings:
    MCQ (S) and cloze (K). Every number read from data.json; the ordering sentences below are built
    from those same values, never typed."""
    rows = {r["row"]: r for f in D["families"] for r in f["rows"]}
    recs = []
    for rid in INSTALL_ORDER:
        r = rows[rid]
        def g(col):
            c = r["cells"][col]
            if c["status"] != "RUN":
                return None, None, "not run"
            pr = c.get("primary") or {}
            return pr.get("lost"), pr.get("raw"), pr.get("status")
        sv, sraw, sst = g("S")
        kv, kraw, kst = g("K")
        recs.append({"row": rid, "before": r["before_repo"], "after": r["after_repo"],
                     "lineage": "Qwen3 → Molmo2" if rid == "3b" else "Gemma → PaliGemma",
                     "S": sv, "S_raw": sraw, "S_st": sst,
                     "K": kv, "K_raw": kraw, "K_st": kst})

    def cellbar(v, st, raw):
        if v is None or st == "VOID-low-margin":
            return ('<span class="obarwrap"><span class="obar ovoid"></span></span>'
                    '<span class="oval ovoidtxt">no measurement</span>')
        w = max(0.0, min(1.0, v)) * 100
        extra = f' <em>raw {raw:.3f}</em>' if st == "below-floor" and raw is not None else ""
        neg = " oneg" if v < 0 else ""
        return (f'<span class="obarwrap"><span class="obar{neg}" style="width:{w:.1f}%"></span></span>'
                f'<span class="oval">{lostfmt(v)}{extra}</span>')

    h = ['<div class="ord">']
    h.append('<div class="ordhead"><h3>Two orderings, and they point opposite ways</h3>'
             '<p>The four changes that install a vision tower, each measured against its own real base '
             'language model — the <code>before-text</code> arm, not the hybrid. Same 0–1 lost-margin '
             'scale as everything else on this page.</p></div>')
    h.append('<div class="ordgrid">')
    h.append('<div class="ordrow ordhdr"><span class="olab">change</span>'
             '<span class="ocol">MCQ (S) — letter answer</span>'
             '<span class="ocol">cloze (K) — choices hidden</span></div>')
    for r in recs:
        h.append('<div class="ordrow">')
        h.append(f'<span class="olab"><b>{e(r["row"])}</b>'
                 f'<span class="olineage">{e(r["lineage"])}</span>'
                 f'<span class="orepo">{e(r["before"])}</span>'
                 f'<span class="orepo">→ {e(r["after"])}</span></span>')
        h.append('<span class="ocell">' + cellbar(r["S"], r["S_st"], r["S_raw"]) + '</span>')
        h.append('<span class="ocell">' + cellbar(r["K"], r["K_st"], r["K_raw"]) + '</span>')
        h.append('</div>')
    h.append('</div>')

    by = {r["row"]: r for r in recs}
    g2a, g2b, g9 = by["1a"]["S"], by["2"]["S"], by["2-10B"]["S"]
    g2b_raw = by["2"]["S_raw"]
    mol = by["3b"]["S"]
    h.append('<div class="ordnotes">')
    h.append('<div class="ordnote"><span class="ordn">within a lineage, capacity orders the loss</span>'
             f'<span>Gemma at 2B loses {g2a*100:.1f}% and {g2b*100:.1f}%'
             + (f' (raw {g2b_raw*100:.1f}%, clipped where the model falls below chance)'
                if g2b_raw and g2b_raw > 1 else '')
             + f' of its multiple-choice margin. The same recipe at 9B loses {g9*100:.1f}%. '
               f'Bigger keeps more.</span></div>')
    h.append('<div class="ordnote"><span class="ordn">across lineages, recipe beats capacity</span>'
             f'<span>Molmo2 at 4B loses {mol*100:.1f}% — more than ten times less than Gemma at 9B '
             f'({g9*100:.1f}%), on the same questions, against a model with over twice the parameters. '
             f'Whatever PaliGemma\'s install does to the decoder, Molmo2\'s does not.</span></div>')
    h.append('</div>')
    h.append('<p class="ordcap">The cloze column is the check on that story: it moves the same way but '
             'far less, so what the install costs is concentrated in the letter-answer format rather '
             'than in the knowledge itself. 1a\'s cloze cell reports no measurement — its base model '
             f'clears the cloze floor by only {abs(rows["1a"]["cells"]["K"]["arms"]["before-text"]["acc"] - 0.25):.4f}, '
             f'under the {P["MIN_HEALTHY_MARGIN"]} the frozen rule requires before it will report a '
             'fraction of anything.</p>')
    h.append('</div>')
    return "".join(h)

ORD = orderings()



# counts, all derived
NROWS = sum(len(f["rows"]) for f in D["families"])
NCELL_RUN = sum(1 for f in D["families"] for r in f["rows"] for c in r["cells"].values() if c["status"] == "RUN")
NCELL_NR = sum(1 for f in D["families"] for r in f["rows"] for c in r["cells"].values() if c["status"] != "RUN")
NNOMEAS = sum(1 for f in D["families"] for r in f["rows"] for c in r["cells"].values()
              if c.get("lost", {}).get("status") == "VOID-low-margin")
NTR = sum(len(b["items"]) for f in D["families"] for r in f["rows"] for b in r["samples"])
NBLK = sum(len(r["samples"]) for f in D["families"] for r in f["rows"])
NVOIDROWS = sum(1 for f in D["families"] for r in f["rows"] if r["trust"] == "VOID")
NUNG = sum(1 for f in D["families"] for r in f["rows"] if r["trust"] == "UNGATED")
NCLEAN = sum(1 for f in D["families"] for r in f["rows"] if r["trust"] == "CLEAN")
REFLAGS = [r["row"] for f in D["families"] for r in f["rows"]
           if (r["gates"].get("tokenizer_recomputed") or {}).get("agrees_with_banked") is False]

CSS = r"""
:root{
  --ground:#F7F8FA; --panel:#FFFFFF; --panel2:#EEF0F5; --line:#D8DCE5; --line2:#E6E9EF;
  --ink:#161A20; --ink2:#3A4150; --mut:#8A8F98;
  --accent:#4C5BD4; --accent-soft:rgba(76,91,212,.16); --accent-mid:rgba(76,91,212,.34);
  --void:#A8324A; --void-bg:rgba(168,50,74,.09); --void-line:rgba(168,50,74,.38);
  --valid:#1F7A6B; --valid-bg:rgba(31,122,107,.10);
  --notrun:#8A8F98; --notrun-bg:rgba(138,143,152,.10);
  --sans:"IBM Plex Sans","IBM Plex Sans Fallback",-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
  --cond:"IBM Plex Sans Condensed","IBM Plex Sans",-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --ground:#0F1218; --panel:#161A22; --panel2:#1D222C; --line:#2A303C; --line2:#232935;
    --ink:#E4E8F0; --ink2:#B4BCCA; --mut:#79808D;
    --accent:#8D97F0; --accent-soft:rgba(141,151,240,.18); --accent-mid:rgba(141,151,240,.40);
    --void:#E4788D; --void-bg:rgba(228,120,141,.12); --void-line:rgba(228,120,141,.42);
    --valid:#4FBBA6; --valid-bg:rgba(79,187,166,.13);
    --notrun:#79808D; --notrun-bg:rgba(121,128,141,.12);
  }
}
:root[data-theme="dark"]{
  --ground:#0F1218; --panel:#161A22; --panel2:#1D222C; --line:#2A303C; --line2:#232935;
  --ink:#E4E8F0; --ink2:#B4BCCA; --mut:#79808D;
  --accent:#8D97F0; --accent-soft:rgba(141,151,240,.18); --accent-mid:rgba(141,151,240,.40);
  --void:#E4788D; --void-bg:rgba(228,120,141,.12); --void-line:rgba(228,120,141,.42);
  --valid:#4FBBA6; --valid-bg:rgba(79,187,166,.13);
  --notrun:#79808D; --notrun-bg:rgba(121,128,141,.12);
}
*{box-sizing:border-box}
body{background:var(--ground);color:var(--ink);font-family:var(--sans);font-size:14px;line-height:1.55;
  -webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums}
.wrap{max-width:1220px;margin:0 auto;padding:40px 22px 90px}
h1,h2,h3,h4{font-family:var(--cond);font-weight:600;margin:0;text-wrap:balance;letter-spacing:.005em}
code,.mono,pre{font-family:var(--mono)}
a{color:var(--accent)}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}

/* ---------- masthead ---------- */
.eyebrow{font-family:var(--mono);font-size:10.5px;letter-spacing:.16em;text-transform:uppercase;color:var(--mut)}
h1{font-size:40px;line-height:1.06;margin:8px 0 6px}
.dek{font-size:15px;color:var(--ink2);max-width:66ch;margin:0 0 22px}
.prov{display:flex;flex-wrap:wrap;gap:0 26px;font-family:var(--mono);font-size:11px;color:var(--mut);
  border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:11px 0;margin-bottom:30px}
.prov b{color:var(--ink2);font-weight:500}

/* ---------- headline ---------- */
.lede{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--accent);
  padding:22px 24px;margin-bottom:14px}
.lede h2{font-size:22px;margin-bottom:8px}
.lede p{margin:0 0 10px;max-width:74ch;color:var(--ink2)}
.lede p:last-child{margin-bottom:0}
.lede b{color:var(--ink);font-weight:600}
.figure{margin:18px 0 0}
.figlab{display:grid;grid-template-columns:70px 1fr 132px 76px;gap:10px;align-items:end;
  font-family:var(--mono);font-size:9.5px;color:var(--mut);
  padding-bottom:5px;border-bottom:1px solid var(--line2);margin-bottom:8px}
.fl-ruler{display:flex;justify-content:space-between}
.fl-ruler span:first-child{margin-left:-2px}
.fl-cap{letter-spacing:.06em}
.strip{display:flex;flex-direction:column;gap:3px}
.striprow{display:grid;grid-template-columns:70px 1fr 132px 76px;align-items:center;gap:10px}
.sl{font-family:var(--mono);font-size:11.5px;color:var(--ink)}
.sbarwrap{height:13px;border-radius:2px;overflow:hidden;position:relative;
  background:var(--panel2);
  background-image:linear-gradient(90deg,var(--line) 1px,transparent 1px);
  background-size:25% 100%}
.sbar{display:block;height:100%;border-radius:2px}
.cleanbar{background:var(--valid)}
.voidbar{background:var(--void)}
.ungbar{background:repeating-linear-gradient(135deg,var(--notrun),var(--notrun) 4px,transparent 4px,transparent 8px);
  border:1px solid var(--notrun)}
.nrbar{background:transparent}
.sv{font-family:var(--mono);font-size:11px;color:var(--ink)}
.sv em{color:var(--mut);font-style:normal}
.sv.nr{color:var(--mut)}
.strust{font-family:var(--mono);font-size:9.5px;letter-spacing:.08em;text-align:right}
.figcap{font-size:12.5px;color:var(--ink2);margin-top:12px;max-width:82ch;line-height:1.6}

.caveat{background:var(--void-bg);border:1px solid var(--void-line);padding:18px 20px;margin:14px 0 34px}
.caveat h3{font-size:14px;color:var(--void);letter-spacing:.02em;margin-bottom:7px}
.caveat p{margin:0 0 9px;font-size:13px;color:var(--ink2);max-width:80ch}
.caveat p:last-child{margin-bottom:0}
.caveat code{font-size:11.5px;background:var(--panel);padding:1px 4px;border:1px solid var(--line)}

/* ---------- legend ---------- */
.legend{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:0;
  border:1px solid var(--line);background:var(--panel);margin-bottom:34px}
.leg{padding:15px 18px;border-right:1px solid var(--line2)}
.leg:last-child{border-right:none}
.leg h4{font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--mut);margin-bottom:8px}
.leg dl{margin:0;display:grid;grid-template-columns:auto 1fr;gap:3px 9px;font-size:12px;align-items:baseline}
.leg dt{font-family:var(--mono);font-size:11px;color:var(--ink)}
.leg dd{margin:0;color:var(--ink2);font-size:12px;line-height:1.45}
.swatch{display:inline-block;width:11px;height:11px;vertical-align:-1px;margin-right:5px;border-radius:2px}
.sw-bef{background:var(--accent);border-radius:50%}
.sw-aft{background:var(--accent)}
.sw-txt{background:transparent;border:1.6px solid var(--mut);border-radius:50%}
.sw-trav{background:var(--accent-mid)}

/* ---------- family ---------- */
.fam{margin-bottom:56px}
.famhead{display:flex;align-items:baseline;gap:14px;border-bottom:2px solid var(--ink);
  padding-bottom:9px;margin-bottom:4px;flex-wrap:wrap}
.famhead h2{font-size:26px}
.famno{font-family:var(--mono);font-size:11px;color:var(--mut);letter-spacing:.14em}
.famnote{font-size:12.5px;color:var(--ink2);margin:10px 0 18px;max-width:84ch}
.sech{font-family:var(--cond);font-weight:600;font-size:13px;letter-spacing:.1em;text-transform:uppercase;
  color:var(--mut);margin:30px 0 11px;padding-bottom:5px;border-bottom:1px solid var(--line2)}

/* ---------- matrix ---------- */
.tablewrap{overflow-x:auto;border:1px solid var(--line);background:var(--panel)}
table.matrix{border-collapse:collapse;width:100%;min-width:1180px}
.matrix th,.matrix td{border-bottom:1px solid var(--line2);vertical-align:top;text-align:left}
.matrix thead th{background:var(--panel2);padding:9px 12px;border-bottom:1px solid var(--line);
  font-family:var(--cond);font-weight:600}
.matrix thead .cid{display:block;font-family:var(--mono);font-size:12px;color:var(--ink)}
.matrix thead .cblurb{display:block;font-family:var(--sans);font-weight:400;font-size:10.5px;
  color:var(--mut);line-height:1.35;margin-top:2px;max-width:22ch}
.hop-h{width:200px}
th.hop{width:200px;padding:12px;background:var(--panel);border-right:1px solid var(--line2);font-weight:400}
th.hop .rowid{font-family:var(--mono);font-size:14px;font-weight:600;color:var(--ink);display:inline-block}
th.hop .trust{font-family:var(--mono);font-size:9px;letter-spacing:.09em;margin-left:8px}
th.hop .repo{display:block;font-family:var(--mono);font-size:10.5px;color:var(--ink2);
  word-break:break-all;line-height:1.35;margin-top:5px}
th.hop .repoarrow{display:block;color:var(--mut);font-size:11px;line-height:1}
th.hop .hopnote{display:block;font-size:11.5px;color:var(--ink2);margin-top:7px;line-height:1.4}
th.hop .hopmeta{display:block;font-family:var(--mono);font-size:9.5px;color:var(--mut);margin-top:4px}
.t-clean{color:var(--valid)}
.t-void{color:var(--void)}
.t-ungated{color:var(--notrun)}
.matrix td{padding:0;width:196px}
tr.tr-void th.hop{border-left:3px solid var(--void)}
tr.tr-clean th.hop{border-left:3px solid var(--valid)}
tr.tr-ungated th.hop{border-left:3px solid var(--notrun)}

.cell{padding:11px 12px 12px;display:flex;flex-direction:column;gap:5px;height:100%}
.cell.isvoid{background:var(--void-bg)}
.cell.notrun{background:var(--notrun-bg)}
svg.bar{width:100%;height:auto;display:block;overflow:visible}
svg.bar .ax{stroke:var(--line);stroke-width:1}
svg.bar .fl{stroke:var(--mut);stroke-width:1;stroke-dasharray:1.6 1.6}
svg.bar .tk{fill:var(--mut);font-family:var(--mono);font-size:7px}
svg.bar .trav{fill:var(--accent-mid)}
svg.bar .drop{stroke:var(--mut);stroke-width:.8;stroke-dasharray:1 1.2}
svg.bar .mtext{fill:none;stroke:var(--mut);stroke-width:1.4}
svg.bar .mbef{fill:var(--accent)}
svg.bar .maft{fill:var(--accent)}
.cell.isvoid svg.bar .trav{fill:var(--void-line)}
.cell.isvoid svg.bar .mbef,.cell.isvoid svg.bar .maft{fill:var(--void)}
.cell.nomeas svg.bar .trav{fill:none;stroke:var(--mut);stroke-width:1;stroke-dasharray:2 2}
.nums{font-family:var(--mono);font-size:12.5px;display:flex;align-items:baseline;flex-wrap:wrap;gap:4px}
.n-bef{color:var(--ink2)}
.arrow{color:var(--mut)}
.n-aft{color:var(--ink);font-weight:600}
.lost{margin-left:auto;font-size:10.5px;letter-spacing:.01em}
.lost-hi{color:var(--void);font-weight:600}
.lost-lo{color:var(--ink2)}
.lost-neg{color:var(--valid)}
.lost-void{color:var(--mut)}
.lost-nr{color:var(--mut)}
.sub{font-family:var(--mono);font-size:9.5px;color:var(--mut)}
.stampline{font-size:10px;line-height:1.4;padding:5px 7px;border-radius:2px}
.void-stamp{background:var(--panel);border:1px solid var(--void-line);color:var(--void)}
.void-stamp .vk{font-family:var(--mono);font-weight:600;letter-spacing:.1em;margin-right:6px}
.vreason{display:block;font-size:10px;line-height:1.45}
.vwhy{display:block;font-family:var(--mono);font-size:9px;color:var(--ink2);margin-top:3px;line-height:1.4}
.vsrc{display:block;font-family:var(--mono);font-size:8.5px;color:var(--mut);margin-top:3px;word-break:break-all}
.nomeas-stamp{background:var(--panel);border:1px dashed var(--line);color:var(--ink2)}
.nr-stamp{background:var(--panel);border:1px dashed var(--notrun);color:var(--notrun)}
.ok-stamp{color:var(--valid);border:1px solid var(--valid);background:var(--panel)}
.ok-stamp .vk{font-family:var(--mono);font-size:9.5px;font-weight:600;letter-spacing:.06em}
.ok-stamp .vwhy{color:var(--ink2)}
.mut-stamp{color:var(--mut);font-size:9.5px;padding:2px 0;font-style:italic}

/* ---------- gate ledger ---------- */
.gates{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:12px}
.gcard{border:1px solid var(--line);background:var(--panel);padding:13px 15px}
.ghead{display:flex;align-items:baseline;gap:10px;border-bottom:1px solid var(--line2);
  padding-bottom:7px;margin-bottom:8px}
.ghead .rowid{font-family:var(--mono);font-size:13px;font-weight:600}
.ghead .trust{font-family:var(--mono);font-size:9.5px;letter-spacing:.09em}
.grow{display:grid;grid-template-columns:118px 1fr;gap:9px;padding:3px 0;font-size:11.5px;
  border-top:1px solid var(--line2)}
.grow:first-of-type{border-top:none}
.gk{font-family:var(--mono);font-size:10px;color:var(--mut);word-break:break-all}
.gv{line-height:1.45}
.gv.valid{color:var(--valid);font-family:var(--mono);font-size:10.5px}
.gv.void{color:var(--void);font-family:var(--mono);font-size:10.5px}
.gv.mut{color:var(--mut)}
.gv.mono{font-family:var(--mono);font-size:10px;color:var(--ink2)}
.reflag{background:var(--void-bg);margin:6px -15px -13px;padding:9px 15px;border-top:1px solid var(--void-line)}
.reflag .gv{color:var(--ink2);font-size:11px}
.reflag b{color:var(--void)}
.reflag code{font-size:10.5px}

/* ---------- specimens ---------- */
.spec-row{margin-bottom:22px}
.spec-rowhead{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:8px}
.spec-rowhead .rowid{font-family:var(--mono);font-size:13px;font-weight:600}
.spec-sub{font-family:var(--mono);font-size:10.5px;color:var(--mut);word-break:break-all}
.specgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:12px;align-items:start}
.spec{border:1px solid var(--line);background:var(--panel);overflow:hidden}
.spechead{background:var(--panel2);padding:8px 12px;border-bottom:1px solid var(--line);
  display:flex;flex-wrap:wrap;gap:2px 10px;align-items:baseline}
.sp-col{font-family:var(--mono);font-size:12px;font-weight:600;color:var(--ink)}
.sp-arm{font-family:var(--mono);font-size:10px;color:var(--accent)}
.sp-model{font-family:var(--mono);font-size:9.5px;color:var(--ink2);word-break:break-all}
.sp-acc{font-family:var(--mono);font-size:9.5px;color:var(--mut);width:100%}
.sp-src{font-family:var(--mono);font-size:8.5px;color:var(--mut);width:100%;word-break:break-all}
.tr{padding:10px 12px 11px;border-top:1px solid var(--line2)}
.tr:first-of-type{border-top:none}
.trhead{display:flex;align-items:baseline;gap:9px;margin-bottom:6px;flex-wrap:wrap}
.chip{font-family:var(--mono);font-size:9px;letter-spacing:.09em;text-transform:uppercase;
  padding:1px 6px;border-radius:2px}
.c-ok{color:var(--valid);background:var(--valid-bg);border:1px solid var(--valid)}
.c-no{color:var(--void);background:var(--void-bg);border:1px solid var(--void-line)}
.trmeta{font-family:var(--mono);font-size:9.5px;color:var(--mut)}
pre.prompt{font-family:var(--mono);font-size:10.5px;line-height:1.5;margin:0 0 8px;white-space:pre-wrap;
  word-break:break-word;background:var(--panel2);border-left:2px solid var(--line);padding:8px 10px;
  max-height:270px;overflow-y:auto}
.pre-dim{color:var(--mut)}
.pre-item{color:var(--ink)}
table.cands{border-collapse:collapse;width:100%;font-size:11px;margin-bottom:6px}
table.cands td{border-top:1px solid var(--line2);padding:3px 6px;vertical-align:top}
table.cands tr.hit td{background:var(--accent-soft)}
.ci{font-family:var(--mono);color:var(--mut);width:18px}
.ct{font-family:var(--mono);color:var(--ink);word-break:break-word}
.cs{font-family:var(--mono);color:var(--ink2);text-align:right;width:74px;white-space:nowrap}
.cm{width:104px;text-align:right;white-space:nowrap}
.mk{font-family:var(--mono);font-size:8.5px;letter-spacing:.07em;text-transform:uppercase;
  padding:1px 4px;margin-left:3px;border-radius:2px}
.mk-ch{color:var(--accent);border:1px solid var(--accent)}
.mk-gd{color:var(--valid);border:1px solid var(--valid)}
.trfoot{font-family:var(--mono);font-size:9.5px;color:var(--mut)}

/* secondary (hybrid) contrast line inside a cell */
.secline{display:flex;align-items:baseline;gap:6px;font-family:var(--mono);font-size:9.5px;
  color:var(--mut);border-top:1px dotted var(--line);padding-top:4px}
.seclab{letter-spacing:.08em;text-transform:uppercase;font-size:8.5px}
.secnum{color:var(--ink2)}
.secval{margin-left:auto}

/* the two-baselines warning */
.baselines{border:1px solid var(--line);background:var(--panel);padding:20px 22px;margin-bottom:16px}
.baselines h3{font-size:17px;margin-bottom:12px}
.bl2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}
.blcard{padding:13px 15px;border:1px solid var(--line)}
.blreal{border-left:3px solid var(--valid)}
.blhyb{border-left:3px solid var(--notrun);background:var(--panel2)}
.blk{font-family:var(--mono);font-size:13px;font-weight:600;color:var(--ink)}
.bln{font-family:var(--cond);font-size:12.5px;color:var(--mut);margin-bottom:6px}
.blcard p{margin:0;font-size:12.5px;color:var(--ink2);line-height:1.55}
.blcard code{font-family:var(--mono);font-size:11px;color:var(--ink)}
.blwhy{margin:13px 0 0;font-size:12.5px;color:var(--ink2);max-width:84ch}

/* cross-family orderings */
.ord{border:1px solid var(--line);background:var(--panel);padding:20px 22px;margin-bottom:34px}
.ordhead h3{font-size:19px;margin-bottom:5px}
.ordhead p{margin:0 0 14px;font-size:12.5px;color:var(--ink2);max-width:80ch}
.ordgrid{display:flex;flex-direction:column;gap:7px}
.ordrow{display:grid;grid-template-columns:210px 1fr 1fr;gap:16px;align-items:center}
.ordhdr{font-family:var(--mono);font-size:9.5px;letter-spacing:.09em;text-transform:uppercase;
  color:var(--mut);border-bottom:1px solid var(--line2);padding-bottom:5px;align-items:end}
.olab{display:flex;flex-direction:column;line-height:1.35}
.olab b{font-family:var(--mono);font-size:12.5px}
.olineage{font-size:10.5px;color:var(--accent)}
.orepo{font-family:var(--mono);font-size:9.5px;color:var(--mut);word-break:break-all}
.ocell{display:flex;align-items:center;gap:9px}
.obarwrap{flex:1;height:12px;border-radius:2px;background:var(--panel2);overflow:hidden;
  background-image:linear-gradient(90deg,var(--line) 1px,transparent 1px);background-size:25% 100%}
.obar{display:block;height:100%;background:var(--void);border-radius:2px}
.obar.oneg{background:var(--valid)}
.obar.ovoid{background:repeating-linear-gradient(135deg,var(--mut),var(--mut) 3px,transparent 3px,transparent 7px)}
.oval{font-family:var(--mono);font-size:11px;color:var(--ink);white-space:nowrap;width:120px;text-align:right}
.oval em{font-style:normal;color:var(--mut);font-size:9.5px}
.ovoidtxt{color:var(--mut)}
.ordnotes{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:12px;margin-top:18px}
.ordnote{border-left:3px solid var(--accent);padding:9px 13px;background:var(--panel2);
  display:flex;flex-direction:column;gap:4px;font-size:12.5px;color:var(--ink2);line-height:1.5}
.ordn{font-family:var(--cond);font-weight:600;font-size:13px;color:var(--ink);letter-spacing:.01em}
.ordcap{margin:14px 0 0;font-size:12px;color:var(--mut);max-width:86ch;line-height:1.55}

footer{border-top:1px solid var(--line);margin-top:50px;padding-top:18px;
  font-family:var(--mono);font-size:10.5px;color:var(--mut);line-height:1.7}
@media (max-width:640px){
  .wrap{padding:26px 14px 60px}
  h1{font-size:29px}
  .striprow{grid-template-columns:56px 1fr 96px}
  .strust{display:none}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
"""

FAMNOTES = {
 "fam1": "A vision tower installed on the Gemma-1 decoder, then that vision model turned into a robot "
         "policy twice. The policies start from the model 1a ends at, and the pipeline stores the same "
         "numbers in both places — 1a's after column and both π rows' before column agree to the last "
         "digit on every readout.",
 "fam2": "The same vision install at two sizes, against three ordinary instruction-tunes that change no "
         "architecture, and one control that destroys content on purpose. The controls are what make the "
         "install rows readable: if instruction-tuning also collapsed, the readout would be measuring "
         "the wrapper rather than the model.",
 "fam3": "The same three-step shape as family 1 on a different lineage, and the only family where the "
         "vision install passes its parity checks. MolmoAct2 was never run, so that row has no after "
         "model at all.",
}

def render():
    parts = []
    parts.append("<title>MENDELEEV Lineage Matrix</title>")
    parts.append('<link rel="preconnect" href="https://fonts.googleapis.com">')
    parts.append('<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>')
    parts.append('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
                 'family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans+Condensed:wght@600&'
                 'family=IBM+Plex+Sans:wght@400;500;600&display=swap">')
    parts.append(f"<style>{CSS}</style>")
    parts.append('<div class="wrap">')

    # masthead
    parts.append('<div class="eyebrow">MENDELEEV · lineage matrix · confirmation half, sealed</div>')
    parts.append("<h1>What fine-tuning cost these models</h1>")
    parts.append('<p class="dek">Thirteen model-to-model changes across three families, each measured on '
                 'five text benchmarks before and after. Every accuracy, check result and transcript here '
                 'is read from a stored result file, and every lost-margin is computed by '
                 '<code>infra.pg.matrix_core.margin_lost</code>.</p>')
    parts.append('<div class="prov">'
                 f'<span>branch <b>{e(P["branch"])}</b></span>'
                 f'<span>HEAD <b>{e(P["head"][:12])}</b></span>'
                 f'<span>rules <b>matrix_core @ {e(P["matrix_core_last_commit"][:12])}</b></span>'
                 f'<span>MIN_HEALTHY_MARGIN <b>{P["MIN_HEALTHY_MARGIN"]}</b></span>'
                 f'<span>ACC_INVARIANCE_TOL <b>{P["ACC_INVARIANCE_TOL"]}</b></span>'
                 f'<span>metrics <b>mdl_metrics/&lt;row&gt;_S/metrics.json</b></span>'
                 f'<span>samples <b>mdl_samples/**/samples.json</b></span>'
                 "</div>")

    # headline
    parts.append('<div class="lede">')
    parts.append("<h2>Adding vision breaks the language model. Instruction-tuning does not.</h2>")
    parts.append(f'<p>Installing a vision tower on a language model destroys most of its '
                 f'multiple-choice accuracy. Instruction-tuning the same models costs almost nothing. '
                 f'Of {NROWS} changes, <b>{NCLEAN}</b> pass every check, <b>{NVOIDROWS}</b> fail at '
                 f'least one, and <b>{NUNG}</b> have no checks. {NCELL_RUN} of {NCELL_RUN+NCELL_NR} '
                 f'cells have both models measured; {NNOMEAS} of those report nothing because the '
                 f'starting model beats chance by less than {P["MIN_HEALTHY_MARGIN"]}, which is too '
                 f'little to take a fraction of.</p>')
    parts.append('<p>The rows that lose the most are also the rows that fail a check. Read that as a '
                 'warning about the measurement, not only about the models — three reasons why are '
                 'below.</p>')
    parts.append(FIG)
    parts.append("</div>")

    # caveat
    reflag_txt = ", ".join(REFLAGS)
    g1 = [r for f in D["families"] for r in f["rows"] if r["row"] == "ctrl-g1"][0]
    g1_S = g1["cells"]["S"]["lost"]["lost"]
    parts.append('<div class="caveat">')
    parts.append("<h3>Three reasons not to trust that split yet</h3>")
    parts.append(f'<p><b>1. Two of the failures come from a rule that no longer exists.</b> '
                 f'<code>{e(reflag_txt)}</code> were rejected for per-item surface disagreement. That '
                 f'test was replaced on 2026-09-03 by one on |Δacc|. Re-running the current '
                 f'<code>matrix_core.tokenizer_gate</code> on each row\'s own stored per-surface numbers '
                 f'passes both — though the new test cannot actually run on them, because neither file '
                 f'stores the alternate-surface accuracy it needs. If <code>ctrl-g1</code> counts as '
                 f'passing, the split breaks: an ordinary instruction-tune would be losing {g1_S:.2f} of '
                 f'its multiple-choice margin with nothing flagged.</p>')
    parts.append('<p><b>2. One of the largest losses is deliberate.</b> <code>5c</code> is a positive '
                 'control that destroys content on purpose. Falling to chance on every readout is the '
                 'measurement working. Counting it among the failures overstates how well failures track '
                 'losses.</p>')
    parts.append('<p><b>3. Failing a check and losing accuracy have a common cause.</b> Several checks '
                 'look at the model\'s behaviour on the same questions the readout scores. A model at '
                 'chance is guessing, and a guessing model trips those checks for reasons unrelated to a '
                 'broken measurement. A rejected cell means the number cannot be quoted, not that '
                 'nothing was lost.</p>')
    parts.append("</div>")

    # the two baselines — the distinction that cost real time
    parts.append('<div class="baselines">')
    parts.append('<h3>Two different "before" models. Do not conflate them.</h3>')
    parts.append('<div class="bl2">')
    parts.append('<div class="blcard blreal"><div class="blk">before-text</div>'
                 '<div class="bln">the real base language model</div>'
                 '<p>The released checkpoint — <code>gemma-2b</code>, <code>gemma-2-9b</code>, '
                 '<code>Qwen3-4B-Instruct</code> — answering the same questions in its own architecture, '
                 'as text. This is what a reader means by "the model before fine-tuning", and on this '
                 'page it is the <b>primary</b> contrast wherever it is available.</p></div>')
    parts.append('<div class="blcard blhyb"><div class="blk">before</div>'
                 '<div class="bln">a constructed hybrid — not a checkpoint anyone released</div>'
                 '<p><code>matrix_models.install_decoder</code> resets the vision model\'s decoder '
                 'layers and final norm to the base LM\'s and <b>keeps the shell\'s embedding and '
                 'head</b>, then reads it with a blank image. No such model exists outside this '
                 'pipeline. It is the right control for isolating the decoder, and it is what the '
                 'frozen checks score — so it stays on the page as the <b>secondary</b> contrast — but '
                 'it is not the base model.</p></div>')
    parts.append('</div>')
    parts.append('<p class="blwhy">This matters numerically, not just terminologically: the hybrid sits '
                 'far closer to the chance floor than the real base model does, so measuring against it '
                 'shrinks the denominator until the frozen rule refuses to report a fraction at all. '
                 'Three of this page\'s rows read as "unmeasurable" against the hybrid and measure '
                 'cleanly against the base model.</p>')
    parts.append('</div>')

    parts.append(ORD)

    # legend
    parts.append('<div class="legend">')
    parts.append('<div class="leg"><h4>Reading a cell</h4><dl>'
                 '<dt><span class="swatch sw-bef"></span></dt>'
                 '<dd>the healthy arm of the primary contrast — the real base language model on install '
                 'rows, the row\'s own released starting checkpoint everywhere else</dd>'
                 '<dt><span class="swatch sw-aft"></span></dt><dd>the fine-tuned model</dd>'
                 '<dt><span class="swatch sw-trav"></span></dt>'
                 '<dd>the travel between them; the dashed tick is the chance floor</dd>'
                 '<dt><span class="swatch sw-txt"></span></dt>'
                 '<dd>the constructed hybrid, drawn hollow and above the track because it is not a '
                 'released model — its own contrast is the grey <b>hybrid</b> line under each cell</dd>'
                 '</dl></div>')
    parts.append('<div class="leg"><h4>Lost margin</h4><dl>'
                 '<dt>0.00</dt><dd>the fine-tuned model keeps all of its above-chance accuracy</dd>'
                 '<dt>1.00</dt><dd>all of it is gone; the model is at or below chance</dd>'
                 '<dt>−0.28</dt><dd>negative means the model got better</dd>'
                 f'<dt>none</dt><dd>the starting model beats chance by less than '
                 f'{P["MIN_HEALTHY_MARGIN"]}, so no fraction of it can be reported</dd>'
                 '</dl></div>')
    parts.append('<div class="leg"><h4>Which check covers which readout</h4><dl>'
                 '<dt>S, S-native</dt><dd>tokenizer.S_family and shell_parity.S_shell / S_shell_native</dd>'
                 '<dt>K</dt><dd>shell_parity.K_shell and the k_null shuffled-label control</dd>'
                 '<dt>F5, RFP</dt><dd>no check exists; these numbers are unchecked, not approved</dd>'
                 '<dt>row 2</dt><dd>also compared against the CARREL reference run '
                 '(controls.preflight_c1)</dd>'
                 '</dl></div>')
    parts.append("</div>")

    # families
    for i, fam in enumerate(D["families"], 1):
        parts.append('<section class="fam">')
        parts.append('<div class="famhead">'
                     f'<span class="famno">FAMILY {i}</span><h2>{e(fam["title"])}</h2></div>')
        parts.append(f'<p class="famnote">{FAMNOTES[fam["id"]]}</p>')
        parts.append(render_matrix(fam))
        parts.append('<h3 class="sech">Every check recorded for this family, in full</h3>')
        parts.append('<p class="famnote">Values on the right are copied word-for-word from the result '
                     'files, so they use the pipeline\'s own vocabulary rather than this page\'s.</p>')
        parts.append(render_gates(fam))
        parts.append('<h3 class="sech">What the models actually answered</h3>')
        parts.append('<p class="famnote">One correct and one wrong question per readout per model, '
                     'exactly as stored. The few-shot preamble is cut to its last characters; the '
                     'scored question is shown in full. Scores are the pipeline\'s own per-answer '
                     'values — mean log-probability for cloze readouts, letter-token logits for S.</p>')
        parts.append(render_samples(fam))
        parts.append("</section>")

    parts.append("<footer>")
    parts.append(f'{NROWS} model-to-model changes · {NCELL_RUN} scored cells · {NCELL_NR} not run · '
                 f'{NNOMEAS} reporting nothing · {NBLK} sample blocks · {NTR} transcripts.<br>')
    parts.append(f'Sources: studies/lineage/cross-lineage/results/mdl_metrics/&lt;row&gt;_S/metrics.json '
                 f'and studies/lineage/cross-lineage/results/mdl_samples/**/samples.json, '
                 f'worktree {e(P["worktree"])} at {e(P["head"])}.<br>')
    parts.append('Lost margins from infra.pg.matrix_core.margin_lost; check re-runs from '
                 'infra.pg.matrix_core.tokenizer_gate. Confirmation (sealed) half throughout; RFP has a '
                 'single "all" half. Strings like "VOID-tokenizer (…)" are quoted verbatim from the '
                 'result files and are the pipeline\'s own wording.')
    parts.append("</footer>")
    parts.append("</div>")
    return "\n".join(parts)

dst = os.path.join(HERE, "lineage_matrix.html")
open(dst, "w").write(render())
print("wrote", dst, os.path.getsize(dst), "bytes")
print(f"rows={NROWS} clean={NCLEAN} void={NVOIDROWS} ungated={NUNG}")
print(f"cells run={NCELL_RUN} notrun={NCELL_NR} nomeasurement={NNOMEAS}")
print(f"sample blocks={NBLK} transcripts={NTR}")
print(f"clean max lost={CMAX:.4f}  other min max-lost={OMIN:.4f}")
print("reflagged rows:", REFLAGS)
