"""Builds Figures 6-11 HTML for the lineage-map artifact. All numbers from banked artifacts
(sav_a result table; lacuna_agg_final; plenum_text_1; plenum_agg_fc; plenum_census*)."""
import json, math

def esc(s): return s.replace('&','&amp;').replace('<','&lt;').replace('"','&quot;')

# ---------- FIG 6 — the relearning race ----------
def fig6():
    W,H = 660,250; L,R,T,B = 50,555,16,205
    def px(n): return L + (math.log10(n)-math.log10(256))/(math.log10(16000)-math.log10(256))*(R-L)
    def py(s): return B - (s+0.1)/1.1*(B-T)
    pg1 = [(256,-0.05),(1000,0.25),(4000,0.65),(16000,0.81)]
    pi0 = [(256,0.01),(1000,0.05),(4000,0.09),(16000,0.15)]
    def line(pts, color, name, tipfmt):
        d = ' '.join(f"{px(n):.0f},{py(s):.0f}" for n,s in pts)
        dots = ''.join(f'<circle cx="{px(n):.0f}" cy="{py(s):.0f}" r="5" style="fill:{color}" data-tip="{name}: recovery {s:+.2f} after {n:,} examples ({tipfmt})"/>' for n,s in pts)
        return f'<polyline points="{d}" style="fill:none;stroke:{color};stroke-width:2"/>' + dots
    grid = ''.join(f'<line x1="{L}" y1="{py(v):.0f}" x2="{R}" y2="{py(v):.0f}" style="stroke:var(--grid)"/>'
                   f'<text x="{L-8}" y="{py(v)+4:.0f}" text-anchor="end" style="font-size:11px;fill:var(--muted)">{v:g}</text>'
                   for v in [0,0.25,0.5,0.75,1.0])
    xt = ''.join(f'<text x="{px(n):.0f}" y="{B+18}" text-anchor="middle" style="font-size:11px;fill:var(--muted)">{lbl}</text>'
                 for n,lbl in [(256,'256'),(1000,'1k'),(4000,'4k'),(16000,'16k')])
    svg = f'''<svg viewBox="0 0 {W} {H}" role="img" style="width:100%;max-width:{W}px;height:auto">
    {grid}{xt}
    <line x1="{L}" y1="{py(0):.0f}" x2="{R}" y2="{py(0):.0f}" style="stroke:var(--axis);stroke-dasharray:5 4"/>
    <text x="{R+6}" y="{py(0)+4:.0f}" style="font-size:11px;fill:var(--muted)">random model</text>
    {line(pg1,'var(--s1)','PaliGemma','source: sav_a, confirmation half')}
    {line(pi0,'var(--s2)','π0','source: sav_a, confirmation half')}
    <text x="{px(16000)+10:.0f}" y="{py(0.81)+4:.0f}" style="font-size:12px;fill:var(--ink2)">PaliGemma</text>
    <text x="{px(16000)+10:.0f}" y="{py(0.15)+4:.0f}" style="font-size:12px;fill:var(--ink2)">π0</text>
    <text x="{(L+R)//2}" y="{B+34}" text-anchor="middle" style="font-size:11px;fill:var(--muted)">retraining examples given (same recipe for every model)</text>
    </svg>'''
    return f'''<figure class="fig" style="margin:0">
  <h2>Figure 6 — The relearning race: the robot hop erased the head start</h2>
  <p class="how">Take each stage, retrain its text ability with the identical recipe, and track recovery (0 = what a random-weights model achieves, 1 = fully back). PaliGemma races back — halfway by ≈2,900 examples. π0 crawls along the random-model line for all 16,000. So the robot hop didn't hide the ability somewhere recoverable; it consumed the head start itself.</p>
  {svg}
  <p class="how" style="margin-top:8px">π0.5 is not drawn: its curve is statistically indistinguishable from π0's (difference +0.04, confidence interval includes zero). Scope: within the 16,000-example budget and this fixed recipe — slower recovery beyond that is not excluded.</p>
  <details><summary>table view</summary><table><tr><th>examples</th><th>PaliGemma</th><th>π0</th></tr>
  <tr><td>256</td><td>−0.05</td><td>0.01</td></tr><tr><td>1,000</td><td>0.25</td><td>0.05</td></tr>
  <tr><td>4,000</td><td>0.65</td><td>0.09</td></tr><tr><td>16,000</td><td>0.81</td><td>0.15</td></tr></table></details>
  <p class="prov">Source: <code>results/sav</code> (66 banked training runs, frozen verdict family; PaliGemma half-recovery at 2,891 [2,499–3,303] examples) · <code>2026-06-12_sav_a_result.md</code>.</p>
</figure>'''

# ---------- FIG 7 — the gray-square test ----------
def fig7():
    ROWS = [('PaliGemma', 0.3075, 0.5134, '+0.21', 'lacuna_agg_final, free-answer visual Q&A, n=2003 paired items'),
            ('π0.5', 0.2212, 0.6938, '+0.47', 'lacuna_agg_final; CI lower bound +0.45'),
            ('π0', 0.0000, 0.0000, '0.00', 'lacuna_agg_final; identical score with and without the image')]
    mx = 0.75
    rows = ''
    for name, g, r, d, src in ROWS:
        gp, rp = g/mx*100, r/mx*100
        seg = f'<div style="position:absolute;left:{min(gp,rp):.1f}%;width:{abs(rp-gp):.1f}%;top:11px;height:4px;background:var(--axis);border-radius:2px"></div>' if abs(rp-gp)>0.001 else ''
        rows += f'''<div class="grow"><div class="glabel">{name}</div><div class="gtrack" data-tip="{esc(name)}: gray square {g:.2f} → real photo {r:.2f} (Δ {d}). Source: {esc(src)}">
        {seg}
        <div class="gdot gray" style="left:{gp:.1f}%" ></div>
        <div class="gdot real" style="left:{rp:.1f}%"></div>
        <div class="gd" style="left:{max(gp,rp)+2:.1f}%">{d}</div></div></div>'''
    return f'''<figure class="fig" style="margin:0">
  <h2>Figure 7 — The gray-square test: does the picture even matter?</h2>
  <p class="how">Every model answered the same visual questions twice: once with the real photo, once with a flat gray square. The gap between the two dots is how much the model actually uses its eyes. π0's dots sit on top of each other at zero.</p>
  <div class="legend"><span><span class="chip" style="background:var(--axis)"></span>gray square</span><span><span class="chip" style="background:var(--s1)"></span>real photo</span></div>
  <div class="gwrap">{rows}</div>
  <p class="how" style="margin-top:8px"><b>Sharper on multiple-choice:</b> π0's image doesn't just contribute nothing — it <em>subtracts</em> 10 points (a real photo scores below a gray square). And π0's gray-square score (0.41) sits well above a noise-damaged model's (0.19): its weights aren't mush — the image pathway specifically is broken.</p>
  <p class="prov">Source: <code>lacuna_agg_final</code> (paired items, free-answer readout) · multiple-choice callout: <code>plenum</code> forced-choice arm, Δ_perception(π0) = −0.104 · registry row 2026-07-28.</p>
</figure>'''

# ---------- FIG 8 — the test can lie ----------
def fig8():
    def hbar(label, v, color, tip, chance=None):
        ch = f'<div class="chline" style="left:{chance*100:.0f}%" data-tip="chance = {chance:.0%}"></div>' if chance else ''
        return f'''<div class="hrow"><div class="hlabel">{label}</div><div class="htrack" data-tip="{esc(tip)}">{ch}<div class="hfill" style="width:{v*100:.1f}%;background:{color}"></div><span class="hval" style="left:calc({v*100:.1f}% + 8px)">{v:.0%}</span></div></div>'''
    A = (hbar('Gemma 2B · letter (A/B/C/D)', .4225, 'var(--s2)', 'base rfp multiple-choice 42.25% — source plenum_text_1', .25)
       + hbar('Gemma 2B · fill-in answer', .9950, 'var(--s1)', 'base rfp fill-in 99.5% — source plenum_text_1')
       + hbar('PaliGemma · letter (A/B/C/D)', .2685, 'var(--s2)', 'PaliGemma rfp multiple-choice 26.85% ≈ chance (25%) — source plenum_text_1', .25)
       + hbar('PaliGemma · fill-in answer', .6340, 'var(--s1)', 'PaliGemma rfp fill-in 63.4% — source plenum_text_1'))
    D = [('What it was trained on', -0.0043, 0.0356, 'p 0.535 vs p 0.007 (but CI −0.030…+0.083 includes zero → not supported under the frozen rule)'),
         ('How far weights moved', -0.859, 0.1365, 'p 0.951 vs p 0.016'),
         ('Task similarity', -0.092, -0.0735, 'p 0.915 vs p 0.990')]
    lo, hi = -0.95, 0.25
    def dx(v): return (v-lo)/(hi-lo)*100
    drows = ''
    for name, fcv, genv, note in D:
        drows += f'''<div class="drow"><div class="hlabel">{name}</div><div class="dtrack" data-tip="{esc(name)} — ability readout {fcv:+.3f}, format readout {genv:+.3f}. {esc(note)}">
        <div class="chline" style="left:{dx(0):.1f}%"></div>
        <div class="dseg" style="left:{min(dx(fcv),dx(genv)):.1f}%;width:{abs(dx(genv)-dx(fcv)):.1f}%"></div>
        <div class="gdot fcd" style="left:{dx(fcv):.1f}%"></div><div class="gdot gend" style="left:{dx(genv):.1f}%"></div></div></div>'''
    return f'''<figure class="fig" style="margin:0">
  <h2>Figure 8 — The test can lie: broken answer format imitates lost ability</h2>
  <p class="how"><b>Top:</b> the same reading questions (answer is in the passage), scored two ways. PaliGemma looks <em>destroyed</em> if you grade the multiple-choice letter (27% ≈ chance) and <em>half-intact</em> if you accept a fill-in answer (63%). The letter format broke; the ability didn't. Standard benchmarks grade the letter.</p>
  <div class="hgroup">{A}</div>
  <p class="how" style="margin-top:14px"><b>Bottom:</b> the same split shows up in forecasting (Figure 3's game, run on both readouts). Predicting what a model <em>emits</em> (format, ●) works slightly; predicting what it <em>can do</em> (ability, ○) works not at all. Zero line marked; left of it = the signal hurts.</p>
  <div class="legend"><span><span class="chip" style="background:var(--s2)"></span>ability readout</span><span><span class="chip" style="background:var(--s1)"></span>format readout</span></div>
  <div class="hgroup">{drows}</div>
  <p class="how" style="margin-top:8px">Status: the format-vs-ability split is a hypothesis under stress-test — the format side's own confidence interval still includes zero under the frozen rule.</p>
  <p class="prov">Sources: <code>plenum_text_1</code> (reading task, n=2,000) · <code>plenum_agg_fc</code> / <code>plenum_agg_gen2</code> (both fits: same 24 models, same items, same frozen predictors) · result doc §4.1e.</p>
</figure>'''

# ---------- FIG 9 — where abilities come from ----------
def fig9():
    bars = [('language model alone<br><small>(question, no image)</small>', 0.0000, 'question-only Gemma 2B: 0.000 — source plenum ladder R1'),
            ('vision + language,<br><small>untrained connector</small>', 0.0000, 'SigLIP + random projector + Gemma 2B: 0.000 and 0.000 (two random draws) — source plenum ladder R2'),
            ('after vision-language<br><small>training (PaliGemma)</small>', 0.5134, 'PaliGemma free-answer visual Q&A: 0.513 [0.492, 0.534] — the entire ability is created by training — source T6')]
    mx = 0.6; H = 150
    cols = ''
    for i,(lbl, v, tip) in enumerate(bars):
        h = max(3, v/mx*H)
        badge = '<span class="newb" style="position:static;margin-left:6px">NEW</span>' if v>0 else ''
        cols += f'''<div class="f4g"><div class="f4bars" style="height:{H}px"><div class="f4bar" style="width:64px;background:{'var(--s1)' if v>0 else 'var(--na)'};height:{h:.0f}px" data-tip="{esc(tip)}"><div class="dl">{v:.2f}</div></div></div><div class="f4label" style="text-align:center">{lbl}{badge}</div></div>'''
    return f'''<figure class="fig" style="margin:0">
  <h2>Figure 9 — Where abilities come from: not the parts, the training that binds them</h2>
  <p class="how">Visual Q&A score (free answer) for three versions of "vision + language". The parts alone score zero. Gluing them with an untrained connector scores zero. The entire ability appears only after vision-language training.</p>
  <div class="f4">{cols}</div>
  <p class="how" style="margin-top:8px">Honesty note: the free-answer readout is harsh — an untrained combination rambles rather than answering, so part of this gap is "learned to answer at all." Treat 0.51 as a lower bound on the story and the zeros as "no usable ability," not "no information." A graded re-test is queued.</p>
  <p class="prov">Source: <code>plenum</code> ladder rows R1/R2/R3, install contrast T6 = 0.513 [0.492, 0.534], random-projector leak control passed (N3) · result doc §4.1.</p>
</figure>'''

# ---------- FIG 10 — how we almost fooled ourselves ----------
def fig10():
    mx = 560
    def x(v): return v/mx*100
    return f'''<figure class="fig" style="margin:0">
  <h2>Figure 10 — How we almost fooled ourselves: the test that everything fails</h2>
  <p class="how">We asked: are the weight-changes from fine-tuning "low-rank" (concentrated in few directions)? The standard comparison: is their concentration below what a random change would show? Every one of 126 changes passed — a textbook positive result, p ≈ 10⁻²⁰². Then the control: the <em>untouched original weights</em> also "pass" — 122 of 126. The test doesn't detect low-rank fine-tuning; it detects "not random," which is true of every trained network.</p>
  <div class="nline">
    <div class="nband" style="left:{x(509):.1f}%;width:{max(x(518)-x(509),1.4):.1f}%" data-tip="What a random change of the same size measures: concentration 509–518. This is the comparison band the test used."></div>
    <div class="nmark" style="left:{x(110):.1f}%" data-tip="Fine-tuning weight-changes: median 110. All 126 below the band — 'significant!'"><span>fine-tune changes · 110</span></div>
    <div class="nmark alt" style="left:{x(82):.1f}%" data-tip="The unmodified base model's own weight matrices: median 82. 122 of 126 ALSO below the band — the control that killed the conclusion."><span>untouched base weights · 82</span></div>
    <div class="nzero">0</div><div class="nmax">{mx}</div>
  </div>
  <p class="how" style="margin-top:8px">The changes are actually <em>more</em> spread out than the weights they edit (ratio 1.33). Conclusion withdrawn before publication; the frozen rule was reported as computed, with the control attached. <b>Lesson: build the test that cannot be fooled, not the threshold that flags suspicion.</b></p>
  <div class="tiles" style="margin-top:12px">
    <div class="tile"><div class="n">14</div><div class="l">defects found by measurement during the run</div></div>
    <div class="tile"><div class="n">6</div><div class="l">claims retracted — every one caught by re-checking a number already used in an argument</div></div>
    <div class="tile"><div class="n">10</div><div class="l">findings from the independent adversarial review, all folded</div></div>
  </div>
  <details><summary>three examples of numbers that looked better than they were</summary><table>
  <tr><th>what it looked like</th><th>what it was</th></tr>
  <tr><td>a reference score of 0.7747, reused across the write-up</td><td>measured on a different 1,500-item sample; the matched-sample value is 0.7815 — cross-sample mixing, caught by a provenance audit</td></tr>
  <tr><td>a suspiciously high score flagged as data contamination</td><td>the contamination stamp was keyed to the wrong object; the clean re-measurement scored 0.846 — the overlap was worth only 0.016</td></tr>
  <tr><td>"the added training barely moves the model" — nearly written up as a finding</td><td>a stale-weights artifact: the comparison was reading unupdated weights</td></tr>
  </table></details>
  <p class="prov">Sources: <code>plenum census</code> (2c + base-matrix control) · result doc §4.1, §7 (critic pass) · execution journal (defect ledger).</p>
</figure>'''

# ---------- FIG 11 — weight movement vs damage ----------
def fig11():
    rows = json.load(open('data/scatter.json'))
    W,H = 660,300; L,R,T,B = 56,600,14,250
    lo, hi = math.log10(0.0018), math.log10(0.20)
    def px(v): return L + (math.log10(v)-lo)/(hi-lo)*(R-L)
    def py(s): return B - (s-0.35)/0.68*(B-T)
    dots, labels = '', ''
    LABELED = {'refcoco-seg':(8,-8),'scicap':(8,-8),'nlvr2':(8,12),'vqav2':(8,-6),'coco35l':(-58,-8)}
    for r in rows:
        cx, cy = px(r['dw']), py(r['meanS'])
        dots += f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="5.5" style="fill:var(--s1);fill-opacity:.85" data-tip="{r["unit"]} fine-tune: weights moved {r["dw"]*100:.1f}% (median, language model), abilities kept {r["meanS"]:.2f} (mean of 3, capability readout)"/>'
        if r['unit'] in LABELED:
            ox, oy = LABELED[r['unit']]
            labels += f'<text x="{cx+ox:.0f}" y="{cy+oy:.0f}" style="font-size:10.5px;fill:var(--ink2)">{r["unit"]}</text>'
    grid = ''.join(f'<line x1="{L}" y1="{py(v):.0f}" x2="{R}" y2="{py(v):.0f}" style="stroke:var(--grid)"/><text x="{L-8}" y="{py(v)+4:.0f}" text-anchor="end" style="font-size:11px;fill:var(--muted)">{v:.1f}</text>' for v in [0.4,0.6,0.8,1.0])
    xt = ''.join(f'<line x1="{px(v):.0f}" y1="{B}" x2="{px(v):.0f}" y2="{B+4}" style="stroke:var(--axis)"/><text x="{px(v):.0f}" y="{B+18}" text-anchor="middle" style="font-size:11px;fill:var(--muted)">{lbl}</text>' for v,lbl in [(0.002,'0.2%'),(0.01,'1%'),(0.05,'5%'),(0.16,'16%')])
    svg = f'''<svg viewBox="0 0 {W} {H}" role="img" style="width:100%;max-width:{W}px;height:auto">{grid}{xt}
    <line x1="{L}" y1="{B}" x2="{R}" y2="{B}" style="stroke:var(--axis)"/>
    {dots}{labels}
    <text x="{(L+R)//2}" y="{B+36}" text-anchor="middle" style="font-size:11px;fill:var(--muted)">how far the language-model weights moved (median relative change, log scale)</text>
    <text x="14" y="{(T+B)//2}" transform="rotate(-90 14 {(T+B)//2})" text-anchor="middle" style="font-size:11px;fill:var(--muted)">abilities kept (mean of 3)</text>
    </svg>'''
    return f'''<figure class="fig" style="margin:0">
  <h2>Figure 11 — Weight movement vs. damage: related in hindsight, useless as a forecast</h2>
  <p class="how">All 24 fine-tunes: how far each moved its language weights (x) vs. how much ability it kept (y). A trend is visible in hindsight (r ≈ −0.7): the two biggest losers moved a lot. But look closer — <b>nlvr2 moved almost nothing (0.8%) and still lost ability, while vqav2 and coco35l moved the most of the "safe" group and lost none.</b> That's why the pre-registered forecast test (Figure 3) fails: on models the fit hasn't seen, weight distance predicts <em>worse than guessing the average</em>. A pattern you can see after the fact is not a signal you can act on before it.</p>
  {svg}
  <p class="how" style="margin-top:8px">The robot models continue the irony off-chart (different measurement shell, so not plotted): π0.5 moved its weights twice as far as π0 — and kept far more (Figure 1).</p>
  <details><summary>table view (24 models)</summary><table><tr><th>model</th><th>weights moved</th><th>abilities kept</th></tr>
  {''.join(f"<tr><td>{r['unit']}</td><td>{r['dw']*100:.1f}%</td><td>{r['meanS']:.2f}</td></tr>" for r in rows)}
  </table></details>
  <p class="prov">Computed today from banked artifacts: survival per model from <code>plenum_agg_fc</code> (capability readout, 3 abilities, mean of per-cell scores); weight movement from <code>plenum_census/2/3</code> (median relative change, language-model matrices). Descriptive view — the confirmatory answer is Figure 3's held-out test.</p>
</figure>'''

EXTRA_CSS = '''
/* figs 6-11 */
.gwrap{display:flex;flex-direction:column;gap:14px;max-width:640px;margin:6px 0}
.grow{display:grid;grid-template-columns:110px 1fr;gap:10px;align-items:center}
.glabel{font-size:13px;text-align:right}
.gtrack{position:relative;height:26px;border-bottom:1px solid var(--grid)}
.gdot{position:absolute;top:7px;width:12px;height:12px;border-radius:50%;transform:translateX(-6px)}
.gdot.gray{background:var(--axis)} .gdot.real{background:var(--s1)}
.gdot.fcd{background:var(--s2)} .gdot.gend{background:var(--s1)}
.gd{position:absolute;top:5px;font-size:11.5px;color:var(--ink2);font-variant-numeric:tabular-nums}
.hgroup{display:flex;flex-direction:column;gap:10px;max-width:640px}
.hrow,.drow{display:grid;grid-template-columns:210px 1fr;gap:10px;align-items:center}
.hlabel{font-size:12.5px;text-align:right;color:var(--ink)}
.htrack,.dtrack{position:relative;height:20px;background:transparent}
.hfill{height:14px;margin-top:3px;border-radius:3px}
.hval{position:absolute;top:2px;font-size:11.5px;color:var(--ink2);font-variant-numeric:tabular-nums}
.chline{position:absolute;top:-2px;bottom:-2px;width:2px;background:var(--axis)}
.dseg{position:absolute;top:8px;height:4px;background:var(--axis);border-radius:2px}
.nline{position:relative;height:64px;margin:18px 4px 4px;border-bottom:2px solid var(--axis)}
.nband{position:absolute;top:0;bottom:0;background:var(--v1);opacity:.55;border-radius:3px}
.nmark{position:absolute;top:14px;bottom:-8px;width:3px;background:var(--s2)}
.nmark.alt{background:var(--ink2)}
.nmark span{position:absolute;left:6px;top:-2px;font-size:11px;color:var(--ink2);white-space:nowrap}
.nmark.alt span{top:22px}
.nzero,.nmax{position:absolute;bottom:-22px;font-size:10.5px;color:var(--muted)}
.nzero{left:0}.nmax{right:0}
svg text{font-family:inherit}
'''

def all_figs():
    return '\n'.join([fig6(), fig7(), fig8(), fig9(), fig10(), fig11()])
