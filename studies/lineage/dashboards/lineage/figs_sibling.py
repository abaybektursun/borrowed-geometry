"""Figures 12-16: the reading/recall co-death (main chain) + four sibling-chain lessons.
Numbers verified from result docs 2026-07-31: plenum_text_1 tables; reprice_journal Step 5;
sharpen_result; w18_result; fair_scratch_access_result."""

def esc(s): return s.replace('&','&amp;').replace('<','&lt;').replace('"','&quot;')

# ---------- FIG 12 — reading and recall die together (main chain) ----------
def fig12():
    ROWS = [('Gemma 2B', .4162, .9950), ('PaliGemma', .3380, .6340), ('π0', .2428, .2500), ('π0.5', .2646, .3105)]
    mx = 1.0
    rows = ''
    for name, recall, read in ROWS:
        rp, dp = read/mx*100, recall/mx*100
        rows += f'''<div class="grow"><div class="glabel">{name}</div>
        <div class="gtrack" data-tip="{esc(name)} — knowledge recall (from memory): {recall:.1%} · reading (answer printed in the prompt): {read:.1%}. Chance = 25%. Source: plenum_text_1, n=2,000 each.">
        <div class="chline" style="left:25%"></div>
        <div style="position:absolute;left:{min(rp,dp):.1f}%;width:{abs(rp-dp):.1f}%;top:11px;height:4px;background:var(--axis);border-radius:2px"></div>
        <div class="gdot" style="left:{dp:.1f}%;background:var(--s2)"></div>
        <div class="gdot" style="left:{rp:.1f}%;background:var(--s1)"></div>
        <div class="gd" style="left:{max(rp,dp)+2:.1f}%">{read:.0%} / {recall:.0%}</div></div></div>'''
    return f'''<figure class="fig" style="margin:0">
  <h2>Figure 12 — Reading and recall die together: π0 fails even when the answer is printed in the prompt</h2>
  <p class="how">Two tests per model. <b>Recall</b> (orange): answer a question from memory. <b>Reading</b> (blue): answer a question whose answer is printed right there in the prompt — no knowledge needed. Vertical line = chance. Gemma 2B reads at 99.5%. π0 reads at 25.0% — exactly chance. So calling π0's loss "knowledge deletion" would be wrong: it can't use text at all, knowledge or no knowledge. This is the qualifier that scopes every "deletion" claim on the robot models.</p>
  <div class="legend"><span><span class="chip" style="background:var(--s1)"></span>reading (answer in the prompt)</span><span><span class="chip" style="background:var(--s2)"></span>recall (from memory)</span><span>| chance = 25%</span></div>
  <div class="gwrap">{rows}</div>
  <details><summary>table view</summary><table><tr><th>model</th><th>reading</th><th>recall</th></tr>
  <tr><td>Gemma 2B</td><td>99.5%</td><td>41.6%</td></tr><tr><td>PaliGemma</td><td>63.4%</td><td>33.8%</td></tr>
  <tr><td>π0</td><td>25.0%</td><td>24.3%</td></tr><tr><td>π0.5</td><td>31.1%</td><td>26.5%</td></tr></table></details>
  <p class="prov">Source: <code>plenum_text_1</code> (fill-in readouts, n=2,000 per test; damaged-control floors 27.0%/24.4%) · replicates the earlier reading-control result on this chain.</p>
</figure>'''

SIBLING_DIVIDER = '''<header style="margin-top:8px">
  <p class="eyebrow">The sibling chain · Gemma-2 2B → PaliGemma-2 · same lab, different base model</p>
  <h1 style="font-size:20px">Four lessons from the sibling lineage</h1>
  <p class="sub">The same research program ran a deeper battery on the next model generation. Verdicts carry across chains; exact numbers don't (different base model, different tests) — treat these as the sibling's answers to the same questions.</p>
</header>'''

# ---------- FIG 13 — REPRICE ----------
def fig13():
    W,H = 660,240; L,R,T,B = 50,540,16,195
    xs = [0,1,2,3]; XL = ['0','1k','4k','16k']
    mcq  = [23.33,24.31,34.75,40.94]; clz = [33.40,32.46,33.69,31.05]
    def px(i): return L + i/3*(R-L)
    def py(v): return B - (v-20)/30*(B-T)
    def line(vals, color, name):
        pts = ' '.join(f"{px(i):.0f},{py(v):.0f}" for i,v in zip(xs,vals))
        dots = ''.join(f'<circle cx="{px(i):.0f}" cy="{py(v):.0f}" r="5" style="fill:{color}" data-tip="{name} after {XL[i]} retraining examples: {v:.1f}%"/>' for i,v in zip(xs,vals))
        return f'<polyline points="{pts}" style="fill:none;stroke:{color};stroke-width:2"/>' + dots
    grid = ''.join(f'<line x1="{L}" y1="{py(v):.0f}" x2="{R}" y2="{py(v):.0f}" style="stroke:var(--grid)"/><text x="{L-8}" y="{py(v)+4:.0f}" text-anchor="end" style="font-size:11px;fill:var(--muted)">{v}%</text>' for v in [20,30,40,50])
    xt = ''.join(f'<text x="{px(i):.0f}" y="{B+18}" text-anchor="middle" style="font-size:11px;fill:var(--muted)">{XL[i]}</text>' for i in xs)
    ceil = (f'<line x1="{L}" y1="{py(45.15):.0f}" x2="{R}" y2="{py(45.15):.0f}" style="stroke:var(--s2);stroke-dasharray:4 4;opacity:.6"/>'
            f'<text x="{R+4}" y="{py(45.15)+4:.0f}" style="font-size:10px;fill:var(--s2)">intact 45.2</text>'
            f'<line x1="{L}" y1="{py(38.15):.0f}" x2="{R}" y2="{py(38.15):.0f}" style="stroke:var(--s1);stroke-dasharray:4 4;opacity:.6"/>'
            f'<text x="{R+4}" y="{py(38.15)+4:.0f}" style="font-size:10px;fill:var(--s1)">intact 38.2</text>')
    svg = f'''<svg viewBox="0 0 {W} {H}" role="img" style="width:100%;max-width:{W}px;height:auto">{grid}{xt}{ceil}
    {line(mcq,'var(--s2)','letter accuracy')}{line(clz,'var(--s1)','content accuracy')}
    <text x="{px(3)-4:.0f}" y="{py(40.94)-10:.0f}" text-anchor="end" style="font-size:12px;fill:var(--ink2)">letter: recovers +81%</text>
    <text x="{px(3)-4:.0f}" y="{py(31.05)+16:.0f}" text-anchor="end" style="font-size:12px;fill:var(--ink2)">content: never fell, never recovers (−49%)</text>
    <text x="{(L+R)//2}" y="{B+34}" text-anchor="middle" style="font-size:11px;fill:var(--muted)">retraining examples</text></svg>'''
    return f'''<figure class="fig" style="margin:0">
  <h2>Figure 13 — "Recovery" was the answer format re-learning, not knowledge returning</h2>
  <p class="how">The sibling chain's vision-language training famously "deleted" the base model's knowledge — measured by multiple-choice letters. Retrain it and watch both readouts: the <b>letter</b> score starts at chance (23%) and recovers +81% of the way. The <b>content</b> score (fill-in) starts at 88% of the intact level — the knowledge was never gone — and during "recovery" it doesn't rise at all; it drifts <em>down</em> (−49% of its small gap, CI entirely below zero). What retraining repaired was the answer habit.</p>
  {svg}
  <p class="prov">Source: sealed confirmation run, n=7,453 items, seed 1337 (<code>reprice_confirmationB</code>) · letter recovery +80.7% [74.4, 87.1]; content −49.4% [−84.6, −22.2] · <code>2026-06-15_reprice_journal.md</code> Step 5. Sibling chain — verdict-level lesson.</p>
</figure>'''

# ---------- FIG 14 — SHARP ----------
def fig14():
    W,H = 660,210; L,R,T,B = 50,540,16,165
    ranks = [64,128,256,512]; S = [0.623,0.652,0.660,0.646]
    def px(i): return L + i/3*(R-L)
    def py(v): return B - v/1.0*(B-T)
    pts = ' '.join(f"{px(i):.0f},{py(v):.0f}" for i,v in enumerate(S))
    dots = ''.join(f'<circle cx="{px(i):.0f}" cy="{py(v):.0f}" r="6" style="fill:var(--s1)" data-tip="repair channel rank {ranks[i]}: recovery {v:.3f} — statistically flat across the whole ladder"/>' for i,v in enumerate(S))
    grid = ''.join(f'<line x1="{L}" y1="{py(v):.0f}" x2="{R}" y2="{py(v):.0f}" style="stroke:var(--grid)"/><text x="{L-8}" y="{py(v)+4:.0f}" text-anchor="end" style="font-size:11px;fill:var(--muted)">{v:g}</text>' for v in [0,0.5,1.0])
    xt = ''.join(f'<text x="{px(i):.0f}" y="{B+18}" text-anchor="middle" style="font-size:11px;fill:var(--muted)">rank {r}</text>' for i,r in enumerate(ranks))
    dead = (f'<text x="{px(0):.0f}" y="{py(0.06):.0f}" text-anchor="middle" style="font-size:15px;fill:var(--invalid)">✕</text>'
            f'<text x="{px(0)+12:.0f}" y="{py(0.06)+4:.0f}" style="font-size:10.5px;fill:var(--muted)">what the earlier buggy sweep saw here ("dead" — its scaling was 8× off)</text>')
    svg = f'''<svg viewBox="0 0 {W} {H}" role="img" style="width:100%;max-width:{W}px;height:auto">{grid}{xt}
    <polyline points="{pts}" style="fill:none;stroke:var(--s1);stroke-width:2"/>{dots}{dead}
    <text x="{(L+R)//2}" y="{B+36}" text-anchor="middle" style="font-size:11px;fill:var(--muted)">width of the repair channel allowed during retraining</text></svg>'''
    return f'''<figure class="fig" style="margin:0">
  <h2>Figure 14 — The repair is narrow: fixing the "deletion" fits through a rank-64 channel</h2>
  <p class="how">Retrain the damaged sibling model through repair channels of different widths. Recovery is identical from rank 64 to rank 512 — a flat line. The damage that looked like wholesale destruction repairs through a narrow bottleneck, which fits Figure 13: a broken answer habit is a small thing to fix. Bonus integrity lesson at the ✕: the first version of this experiment concluded "needs rank 512" — a scaling bug in the sweep, caught and overturned.</p>
  {svg}
  <p class="prov">Source: <code>2026-06-13_sharpen_result.md</code> — clean scale-1 ladder 0.623 / 0.652 / 0.660 / 0.646, flat and significant, gate ≤ 64. Sibling chain — verdict-level lesson.</p>
</figure>'''

# ---------- FIG 15 — W18 ----------
def fig15():
    return f'''<figure class="fig" style="margin:0">
  <h2>Figure 15 — Accidental damage is deeper than deliberate damage</h2>
  <p class="how">Two ways the sibling model lost the same capability: an <b>engineered</b> unlearning method built to delete it, and the <b>accidental</b> forgetting caused by ordinary fine-tuning. Repairing the deliberate deletion takes 375 examples (fully restored, 0.93). After 1,000 examples, the accidental damage is still at 0.02 — essentially untouched; its halfway point is estimated at 8,000–10,000 examples. The damage nobody designed is the harder one to undo — over 2.7× deeper by the confirmed bound.</p>
  <div class="hgroup" style="max-width:680px">
    <div class="hrow"><div class="hlabel">deliberate deletion — repaired at</div><div class="htrack" data-tip="Engineered (RMU) unlearning: restored to S = 0.932 [0.739, 1.181] with 375 examples (rank-64 channel: 1.14). Source: w18_result.">
      <div class="hfill" style="width:8.5%;background:var(--s1)"></div><span class="hval" style="left:calc(8.5% + 8px)">375 examples → fully restored (0.93)</span></div></div>
    <div class="hrow"><div class="hlabel">accidental forgetting — after</div><div class="htrack" data-tip="Incidental fine-tuning forgetting: S(1,000 examples) = 0.019 — still broken; halfway estimated at 8,400–10,400 examples (discovery-grade). Source: w18_result.">
      <div class="hfill" style="width:22.7%;background:var(--s2)"></div>
      <div class="hfill" style="left:22.7%;position:absolute;top:3px;width:50%;background:repeating-linear-gradient(45deg,var(--s2),var(--s2) 4px,transparent 4px,transparent 8px);opacity:.5"></div>
      <span class="hval" style="left:calc(74% + 8px)">1,000 → still broken (0.02); halfway ≈ 8–10k (est.)</span></div></div>
  </div>
  <p class="prov">Source: <code>2026-06-12_w18_result.md</code> — confirmed margin: incidental halfway &gt; 1,000 vs engineered 375 (&gt; 2.7×); the 8.4–10.4k figure is discovery-grade. Hatched = estimated region. Sibling chain — verdict-level lesson.</p>
</figure>'''

# ---------- FIG 16 — FAIRSCRATCH ----------
def fig16():
    def pair(title, a_lbl, a, b_lbl, b, mx, unit, tip, betterlow=False):
        rows = ''
        for lbl, v, color in [(a_lbl, a, 'var(--s1)'), (b_lbl, b, 'var(--s2)')]:
            rows += f'''<div class="hrow"><div class="hlabel">{lbl}</div><div class="htrack" data-tip="{esc(tip)}">
            <div class="hfill" style="width:{v/mx*100:.1f}%;background:{color}"></div><span class="hval" style="left:calc({v/mx*100:.1f}% + 8px)">{v:g}{unit}</span></div></div>'''
        return f'<div><h3 style="font-size:13.5px;margin:0 0 8px">{title}</h3><div class="hgroup">{rows}</div></div>'
    left = pair('How hard it fit the training data <small>(loss — lower = fit harder)</small>',
                'pretrained decoder', 0.89, 'from-scratch decoder', 0.12, 1.0, '',
                'Training loss at matched budget: from-scratch 0.12 fits the 16k training labels HARDER than pretrained 0.89. Source: fair_scratch result, Contrast A.')
    right = pair('Ability on questions it never trained on',
                 'pretrained decoder', 0.658, 'from-scratch decoder', 0.016, 0.75, '',
                 'Held-out recovery: pretrained 0.658 vs from-scratch 0.016 = chance (both random draws ≈ chance; gap 0.642 [0.596, 0.693]). Source: fair_scratch result.')
    return f'''<figure class="fig" style="margin:0">
  <h2>Figure 16 — Memorizing isn't having the ability</h2>
  <p class="how">Control experiment on the sibling chain: replace the pretrained language decoder with a fresh random one, then train both on the identical 16,000 examples. The random decoder fits the training data <em>harder</em> (left) — and learns <em>nothing</em> that transfers (right: exactly chance, for every random draw tested). A warm-started model isn't better because it optimizes better; the pretrained weights are what make the ability <em>reachable</em>.</p>
  <div class="panelrow" style="gap:44px">{left}{right}</div>
  <p class="prov">Source: <code>2026-06-23_fair_scratch_access_result.md</code> — gap 0.642 [0.596, 0.693], 3 seeds × 2 decoder draws; the fitted-harder contrast is 0.12 vs 0.89 training loss at matched budget. Sibling chain — verdict-level lesson.</p>
</figure>'''

def all_figs2():
    return '\n'.join([fig12(), SIBLING_DIVIDER, fig13(), fig14(), fig15(), fig16()])
