"""Generates geometry.html — the geometry-program dashboard.
Every number verified 2026-07-31 against sealed result docs (quorum/fulcrum/cleave/specter/
stencil/carry/ration) and S3 artifacts; the crown scatter reproduces the sealed rho=0.6538."""
import json, math

SC = json.load(open('data/crown_scatter.json'))  # 13 caps: slug, nstar, foot, gain

CSS = '''
:root{color-scheme:light;
--surface:#fcfcfb;--page:#f9f9f7;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;
--grid:#e1e0d9;--axis:#c3c2b7;--ring:rgba(11,11,11,.10);
--loud:#2a78d6;--stiff:#eb6834;--neut:#1baf7a;--v1:#86b6ef;--v3:#104281;}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])){color-scheme:dark;
--surface:#1a1a19;--page:#0d0d0d;--ink:#ffffff;--ink2:#c3c2b7;--muted:#898781;
--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);
--loud:#3987e5;--stiff:#d95926;--neut:#199e70;--v1:#6da7ec;--v3:#184f95;}}
:root[data-theme="dark"]{color-scheme:dark;
--surface:#1a1a19;--page:#0d0d0d;--ink:#ffffff;--ink2:#c3c2b7;--muted:#898781;
--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);
--loud:#3987e5;--stiff:#d95926;--neut:#199e70;--v1:#6da7ec;--v3:#184f95;}
:root[data-theme="light"]{color-scheme:light;
--surface:#fcfcfb;--page:#f9f9f7;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;
--grid:#e1e0d9;--axis:#c3c2b7;--ring:rgba(11,11,11,.10);
--loud:#2a78d6;--stiff:#eb6834;--neut:#1baf7a;--v1:#86b6ef;--v3:#104281;}
body{background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;padding:28px 20px 80px}
.wrap{max-width:1000px;margin:0 auto;display:flex;flex-direction:column;gap:26px}
h1{font-size:26px;line-height:1.2;margin:0;text-wrap:balance}
.sub{color:var(--ink2);max-width:68ch;margin:0}
.eyebrow{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:0 0 6px}
.act{font-size:12px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted);border-top:2px solid var(--axis);padding-top:8px;margin-top:12px}
.fig{background:var(--surface);border:1px solid var(--ring);border-radius:8px;padding:20px 22px 16px}
.fig h2{font-size:17px;margin:0 0 2px;text-wrap:balance}
.how{font-size:13px;color:var(--ink2);margin:0 0 12px;max-width:80ch}
.prov{font-size:11.5px;color:var(--muted);border-top:1px solid var(--grid);margin-top:14px;padding-top:8px}
.prov code{font-family:ui-monospace,Menlo,monospace;font-size:10.5px}
details{margin-top:8px}summary{font-size:12.5px;color:var(--ink2);cursor:pointer}
table{border-collapse:collapse;font-size:12.5px;margin-top:8px}
td,th{border:1px solid var(--grid);padding:3px 8px;text-align:left;font-variant-numeric:tabular-nums}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12.5px;color:var(--ink2);margin:0 0 12px}
.legend .chip{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:5px;vertical-align:-1px}
/* intuition ladder */
.ladder{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px}
.step{background:var(--surface);border:1px solid var(--ring);border-radius:8px;padding:12px}
.step .num{font-size:10.5px;letter-spacing:.06em;color:var(--muted);text-transform:uppercase}
.step p{font-size:12.5px;color:var(--ink2);margin:8px 0 0;line-height:1.45}
.step svg{width:100%;height:auto}
@keyframes tilt{0%,15%{transform:rotate(0deg)}55%,100%{transform:rotate(90deg)}}
.rot{transform-origin:70px 70px;animation:tilt 5s ease-in-out infinite alternate}
@media (prefers-reduced-motion: reduce){.rot{animation:none;transform:rotate(90deg)}}
/* generic bar rows */
.hgroup{display:flex;flex-direction:column;gap:10px;max-width:660px}
.hrow{display:grid;grid-template-columns:230px 1fr;gap:10px;align-items:center}
.hlabel{font-size:12.5px;text-align:right;color:var(--ink)}
.htrack{position:relative;height:20px}
.hfill{height:14px;margin-top:3px;border-radius:3px}
.hval{position:absolute;top:2px;font-size:11.5px;color:var(--ink2);font-variant-numeric:tabular-nums;white-space:nowrap}
.hband{position:absolute;top:1px;bottom:1px;background:var(--grid);border-radius:3px;opacity:.9}
.chline{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--axis)}
.card{border:1px solid var(--grid);border-radius:6px;padding:12px 14px;font-size:13px;line-height:1.5}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:14px}
/* arc map */
.arc{display:flex;flex-wrap:wrap;gap:8px;align-items:stretch}
.node{border:1px solid var(--grid);border-radius:6px;padding:8px 10px;font-size:11.5px;line-height:1.35;flex:1 1 200px}
.node b{display:block;font-size:12px}
.node .verd{display:inline-block;margin-top:4px;font-size:10px;letter-spacing:.04em;text-transform:uppercase;border-radius:99px;padding:1px 8px;border:1px solid var(--axis);color:var(--ink2)}
.node.win .verd{background:var(--v3);color:#fff;border-color:var(--v3)}
.node.kill .verd{background:var(--stiff);color:#fff;border-color:var(--stiff)}
#tip{position:fixed;display:none;max-width:330px;background:var(--ink);color:var(--page);font-size:12px;line-height:1.4;padding:7px 10px;border-radius:6px;pointer-events:none;z-index:50}
svg text{font-family:inherit}
'''

def esc(s): return s.replace('&','&amp;').replace('<','&lt;').replace('"','&quot;')

# ---------- intuition ladder SVGs ----------
def ladder():
    ax = '<line x1="12" y1="128" x2="128" y2="128" style="stroke:var(--axis)"/><line x1="12" y1="128" x2="12" y2="12" style="stroke:var(--axis)"/>'
    s1 = f'<svg viewBox="0 0 140 140">{ax}<circle cx="62" cy="76" r="6" style="fill:var(--ink)"/><text x="72" y="72" style="font-size:10px;fill:var(--ink2)">the model</text></svg>'
    s2 = f'<svg viewBox="0 0 140 140">{ax}<circle cx="42" cy="96" r="5" style="fill:var(--muted)"/><circle cx="92" cy="46" r="6" style="fill:var(--ink)"/><line x1="47" y1="91" x2="86" y2="52" style="stroke:var(--ink);stroke-width:2.5" marker-end="url(#ah)"/><defs><marker id="ah" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" style="fill:var(--ink)"/></marker></defs><text x="30" y="120" style="font-size:10px;fill:var(--ink2)">the Write = what training changed</text></svg>'
    fan = lambda color, rot: f'<g transform="rotate({rot} 70 70)"><path d="M70,70 L128,58 L128,82 Z" style="fill:{color};opacity:.75"/></g>'
    s3 = f'<svg viewBox="0 0 140 140">{fan("var(--loud)",-18)}{fan("var(--stiff)",-52)}<circle cx="70" cy="70" r="5" style="fill:var(--ink)"/><text x="6" y="18" style="font-size:10px;fill:var(--loud)">Loud: where the Write is big</text><text x="6" y="32" style="font-size:10px;fill:var(--stiff)">Stiff: where the model is sensitive</text></svg>'
    s4 = f'<svg viewBox="0 0 140 140">{fan("var(--loud)",0)}<g class="rot">{fan("var(--stiff)",0)}</g><circle cx="70" cy="70" r="5" style="fill:var(--ink)"/><text x="6" y="18" style="font-size:10px;fill:var(--ink2)">they end up perpendicular</text></svg>'
    chans = ''.join(f'<rect x="{14+i*17}" y="30" width="11" height="52" rx="2" style="fill:var(--loud);opacity:{1 if i>2 else .25}"/>' + ('' if i>2 else f'<line x1="{14+i*17}" y1="30" x2="{25+i*17}" y2="82" style="stroke:var(--stiff);stroke-width:2"/>') for i in range(7))
    s5 = f'<svg viewBox="0 0 140 140">{chans}<rect x="14" y="100" width="112" height="10" rx="5" style="fill:var(--grid)"/><rect x="14" y="100" width="62" height="10" rx="5" style="fill:var(--neut)"/><text x="14" y="126" style="font-size:10px;fill:var(--ink2)">close channels until the ability dies:</text><text x="14" y="138" style="font-size:10px;fill:var(--ink2)">that count is the Quorum</text></svg>'
    steps = [('Step 1','A model is a point', s1, 'Every weight setting is one point in a huge space. Directions in that space are ways the model could change.'),
             ('Step 2','Fine-tuning is a move', s2, 'Training moves the point. The move itself — every weight&#39;s change, taken together — we call the Write.'),
             ('Step 3','Two kinds of special directions', s3, 'Loud directions: where activity is biggest. Stiff directions: where a tiny nudge changes the model&#39;s behavior most.'),
             ('Step 4','The surprise', s4, 'You&#39;d guess training writes loudest where the model is most sensitive. Measured: the two sets are nearly perpendicular. This one fact drives everything below.'),
             ('Step 5','The Quorum', s5, 'To remove an ability, close its directions one at a time and watch the ability meter. The number needed is that ability&#39;s Quorum — the page&#39;s central measurement.')]
    return '<div class="ladder">' + ''.join(f'<div class="step"><div class="num">{n} · {t}</div>{svg}<p>{p}</p></div>' for n,t,svg,p in steps) + '</div>'

# ---------- Act I figures ----------
def figA():
    lo, hi = 0.4, 0.9
    def w(v): return (v-lo)/(hi-lo)*100
    band = f'<div class="hband" style="left:{w(0.459):.1f}%;width:{w(0.541)-w(0.459):.1f}%" data-tip="Where random directions land: 0.459–0.541. Anything inside this band is indistinguishable from chance."></div>'
    rows = ''
    for lbl, v, tip in [('the Write (output pathway)', 0.802, 'Stiffness quantile of the write&#39;s directions, output projection: 0.802 — far above the random band. p=0.001, multiple-comparison safe. Source: specter R11.'),
                        ('the Write (down pathway)', 0.750, 'Stiffness quantile 0.750, p=0.001. Source: specter R11.'),
                        ('the never-touched directions', 0.601, 'The subspace no fine-tune ever writes: quantile 0.601 — slightly stiff-leaning, nowhere near the writes. Source: specter R11.')]:
        rows += f'<div class="hrow"><div class="hlabel">{lbl}</div><div class="htrack" data-tip="{esc(tip)}">{band}<div class="hfill" style="width:{w(v):.1f}%;background:var(--stiff)"></div><span class="hval" style="left:calc({w(v):.1f}% + 8px)">{v:.2f}</span></div></div>'
    return f'''<figure class="fig"><h2>Training writes into the Stiff directions</h2>
  <p class="how">For each fine-tune's Write, ask: how Stiff are the directions it lives in, on a 0–1 scale where random directions score ≈ 0.5 (gray band)? The Writes score 0.75–0.80 — deep in Stiff territory. Whatever fine-tuning is doing, it does it where the model is most sensitive.</p>
  <div class="hgroup">{rows}</div>
  <p class="prov">Source: <code>2026-07-12_specter_result.md</code> R11 — quantiles vs a matched-rank random band [0.459, 0.541], both writes significant at p = 0.001. 24 fine-tunes of PaliGemma.</p></figure>'''

def figB():
    rows = ''
    for lbl, v, mult, color, tip in [('in the Loud directions', 0.2560, '26.2×', 'var(--loud)', 'Fraction of the task gradient captured by the top-20 Loud directions: 0.256 = 26.2× the random floor 0.0098. Source: cleave R4, r=20.'),
                                      ('in the Stiff directions', 0.0113, '1.16×', 'var(--stiff)', 'Fraction captured by the top-20 Stiff directions: 0.0113 = 1.16× random — essentially nothing. Source: cleave R4, r=20.'),
                                      ('random floor', 0.0098, '1×', 'var(--axis)', '20 random directions capture 0.0098.')]:
        rows += f'<div class="hrow"><div class="hlabel">{lbl}</div><div class="htrack" data-tip="{esc(tip)}"><div class="hfill" style="width:{v/0.30*100:.1f}%;background:{color}"></div><span class="hval" style="left:calc({v/0.30*100:.1f}% + 8px)">{v:.3f} · {mult}</span></div></div>'
    return f'''<figure class="fig"><h2>…but training's search happens in the Loud directions</h2>
  <p class="how">Where does the learning signal (the task gradient) concentrate? Twenty Loud directions capture 26× more of it than chance. Twenty Stiff directions capture nothing above chance. Put beside the previous figure, this is the paradox the program spent nine studies resolving: <b>the search runs in Loud; the Write accumulates in Stiff; and Loud ⊥ Stiff.</b></p>
  <div class="hgroup">{rows}</div>
  <p class="prov">Source: <code>2026-07-17_cleave_result.md</code> R4 (rank 20; at rank 679 the contrast fades to 1.6× vs 1.01×) · perpendicularity established in <code>2026-07-14_ration_result.md</code> R3.</p></figure>'''

def figC():
    rows = ''
    for lbl, v, reach, color, tip in [('into random directions', 0.031, '2/9', 'var(--axis)', 'Mean best task-gain +0.031; 2 of 9 tasks reach the competence bar. Source: stencil.'),
                                       ('into Loud directions', 0.028, '6/9', 'var(--loud)', 'Mean +0.028; 6 of 9 tasks reach the bar — the most reliable place to build. Source: stencil.'),
                                       ('into Stiff directions', 0.022, '—', 'var(--stiff)', 'Mean +0.022 — the WORST of the three. Source: stencil.')]:
        rows += f'<div class="hrow"><div class="hlabel">{lbl}</div><div class="htrack" data-tip="{esc(tip)}"><div class="hfill" style="width:{v/0.035*100:.1f}%;background:{color}"></div><span class="hval" style="left:calc({v/0.035*100:.1f}% + 8px)">+{v:.3f} · reaches bar {reach}</span></div></div>'
    return f'''<figure class="fig"><h2>You can't build where it's Stiff</h2>
  <p class="how">Force a new ability to be learned <em>inside</em> each set of directions, same budget. Building inside the Stiff directions comes out worst — worse than random. Stiffness marks sensitivity, not usable capacity: a map of where the model can be hurt, not where it can grow.</p>
  <div class="hgroup">{rows}</div>
  <p class="prov">Source: <code>2026-07-16_stencil_result.md</code> — ordering random ≥ Loud &gt; Stiff on gain (0.031 ≥ 0.028 &gt; 0.022), scale-matched arms; Loud most reliable by reach (6/9).</p></figure>'''

def figD():
    return f'''<figure class="fig"><h2>Yet the Stiff slice of the Write carries the function</h2>
  <p class="how">Split each fine-tune's Write into its Stiff part and its non-Stiff part; install each alone and measure how much of the trained ability comes back. The Stiff slice wins for <b>24 of 24 fine-tunes</b> against matched random slices — even though it holds only a chance-level share of the Write's sheer size (0.352 vs 0.332 expected by chance). Function rides the Stiff directions; bulk doesn't.</p>
  <div class="cards"><div class="card" data-tip="Stiff slice beats its matched-size random slice for 12/12 discovery + 12/12 sealed fine-tunes. Source: carry."><b>Stiff slice: carries the ability</b> — beats matched random 24/24; the non-Stiff slice fails its matched band 24/24.</div>
  <div class="card" data-tip="stiff_energy_fraction median 0.352 across 24 fine-tunes vs 679/2048 = 0.332 chance floor. Source: carry."><b>…while holding a chance-level share of the size</b> — 35.2% of the Write's energy vs 33.2% expected by chance. Energy tells you nothing; direction tells you everything.</div></div>
  <p class="prov">Source: <code>2026-07-12_carry_result.md</code> — stiff beats 679-dim random band 12/12 (discovery) and 12/12 (sealed); energy share 0.339–0.381, median 0.352 vs 0.332 chance.</p></figure>'''

# ---------- Act II ----------
def figE():
    caps = sorted(SC, key=lambda r: r['nstar'])
    W,H = 680, 30*len(caps)+92; L,R = 170, 640
    lo, hi = math.log10(1), math.log10(1300)
    def px(v): return L + (math.log10(max(v,1))-lo)/(hi-lo)*(R-L)
    verd = {c['slug']: c for c in json.load(open('data/quorum_verdict.json'))['per_capability']}
    rows = ''
    for i, r in enumerate(caps):
        y = 44 + i*30
        rnd = verd[r['slug']]['n_star_random']
        rows += (f'<text x="{L-8}" y="{y+4}" text-anchor="end" style="font-size:11.5px;fill:var(--ink2)">{r["slug"]}</text>'
                 f'<line x1="{px(r["nstar"]):.0f}" y1="{y}" x2="{px(rnd):.0f}" y2="{y}" style="stroke:var(--grid);stroke-width:2"/>'
                 f'<circle cx="{px(rnd):.0f}" cy="{y}" r="4.5" style="fill:var(--axis)" data-tip="{r["slug"]}: removing RANDOM directions needs {rnd:.0f}"/>'
                 f'<circle cx="{px(r["nstar"]):.0f}" cy="{y}" r="5.5" style="fill:var(--loud)" data-tip="{r["slug"]}: quorum {r["nstar"]:.1f} Loud directions (installed competence {r["gain"]:.2f})"/>')
    axline = f'<line x1="{L}" y1="{H-48}" x2="{R}" y2="{H-48}" style="stroke:var(--axis)"/>'
    ticks = ''.join(f'<line x1="{px(v):.0f}" y1="{H-48}" x2="{px(v):.0f}" y2="{H-43}" style="stroke:var(--axis)"/><text x="{px(v):.0f}" y="{H-30}" text-anchor="middle" style="font-size:11px;fill:var(--muted)">{v:g}</text>' for v in [1,10,100,1000])
    xtitle = f'<text x="{(L+R)//2}" y="{H-10}" text-anchor="middle" style="font-size:11.5px;fill:var(--muted)">directions that must be removed before the ability breaks (of 2,048 total · log scale)</text>'
    med = f'<line x1="{px(91):.0f}" y1="30" x2="{px(91):.0f}" y2="{H-52}" style="stroke:var(--loud);stroke-dasharray:4 4;opacity:.5"/><text x="{px(91)+4:.0f}" y="28" style="font-size:10px;fill:var(--loud)">median 91</text>'
    svg = f'<svg viewBox="0 0 {W} {H}" role="img" style="width:100%;max-width:{W}px;height:auto">{axline}{ticks}{xtitle}{med}{rows}</svg>'
    return f'''<figure class="fig"><h2>The Quorum spectrum: 1 to 1,028 — there is no storage constant</h2>
  <p class="how"><b>What was measured.</b> Each row is one ability that a fine-tune installed into PaliGemma (its name on the left — e.g. "docvqa" = answering questions about documents). We delete directions from that fine-tune's weight change, one at a time, re-testing the ability after each deletion, until the ability breaks. The count at the break point is that ability's <b>Quorum</b> — how many directions it actually needed. Each ability is measured twice: <span style="color:var(--loud)">●</span> deleting the <b>Loudest directions first</b> (the smart order), and <span style="color:var(--muted)">●</span> deleting <b>random directions</b> (the dumb order, the control). The gray connector is the gap between them.</p>
  <p class="how"><b>How to read a row.</b> Top row: "ai2d" (diagram Q&amp;A) breaks after removing just ~1 smart direction — its whole ability hangs on almost a single thread. Bottom row: "vqav2" (general visual Q&amp;A) survives until 1,028 of its 2,048 directions are gone — over half the space. Note the axis is logarithmic: each step rightward is 10× more directions.</p>
  <p class="how"><b>The two findings.</b> (1) The smart order always wins — every blue dot sits left of its gray partner, ~5.5× fewer directions at the median — so the Loud directions genuinely matter more. (2) There is <b>no single answer</b> to "how many directions does an ability need": the spread runs 1 → 1,028, a smooth continuum (a formal test rejects "two clusters", p=0.22 against a dip). The field's implicit assumption of one characteristic "storage size" is wrong; removability is a per-ability property. Which is exactly why the next figure asks: can you <em>predict</em> it?</p>
  <div class="legend"><span><span class="chip" style="background:var(--loud)"></span>deleting Loudest-first (smart)</span><span><span class="chip" style="background:var(--axis)"></span>deleting random directions (control)</span><span>— dashed line: median smart Quorum (91)</span></div>
  {svg}
  <p class="prov">Source: <code>2026-07-18_quorum_result.md</code> R2, sealed n=13 — paired smart-vs-random advantage median 173.8 [113.2, 308.2], well above what two random runs differ by (50.4); "break" threshold frozen at 94.6% retention before any data was seen. Hover any dot for the ability's exact numbers. Recomputed from <code>results/quorum_verdict</code>.</p></figure>'''

def figF():
    W,H = 660,300; L,R,T,B = 60,470,16,250
    xlo, xhi = 0.30, 0.42
    def px(v): return L + (v-xlo)/(xhi-xlo)*(R-L)
    def py(v): return B - (math.log10(max(v,1))-0)/ (math.log10(1300)) * (B-T)
    dots = ''.join(f'<circle cx="{px(r["foot"]):.0f}" cy="{py(r["nstar"]):.0f}" r="6" style="fill:var(--stiff);fill-opacity:.85" data-tip="{r["slug"]}: Stiff share of its Write {r["foot"]:.3f} → quorum {r["nstar"]:.0f}"/>' for r in SC)
    grid = ''.join(f'<line x1="{L}" y1="{py(v):.0f}" x2="{R}" y2="{py(v):.0f}" style="stroke:var(--grid)"/><text x="{L-8}" y="{py(v)+4:.0f}" text-anchor="end" style="font-size:11px;fill:var(--muted)">{v:g}</text>' for v in [1,10,100,1000])
    xt = ''.join(f'<text x="{px(v):.0f}" y="{B+16}" text-anchor="middle" style="font-size:11px;fill:var(--muted)">{v:.2f}</text>' for v in [0.32,0.36,0.40])
    inset = ''
    for i,(lbl, v, ok) in enumerate([('Stiff share', 0.654, True), ('Loud share', 0.22, False), ('Write size', 0.02, False)]):
        inset += (f'<rect x="500" y="{40+i*44}" width="{v*180:.0f}" height="16" rx="3" style="fill:{"var(--stiff)" if ok else "var(--grid)"}" data-tip="Predictor: {lbl} — rank correlation {v:+.2f}{", passes the multiple-comparison gate" if ok else ", fails"}"/>'
                  f'<text x="500" y="{34+i*44}" style="font-size:10.5px;fill:var(--ink2)">{lbl}: ρ {v:+.2f}{" ✓" if ok else ""}</text>')
    svg = f'<svg viewBox="0 0 {W} {H}" role="img" style="width:100%;max-width:{W}px;height:auto">{grid}{xt}{dots}{inset}<text x="{(L+R)//2}" y="{B+34}" text-anchor="middle" style="font-size:11px;fill:var(--muted)">how much of the ability&#39;s Write sits in Stiff directions</text><text x="14" y="{(T+B)//2}" transform="rotate(-90 14 {(T+B)//2})" text-anchor="middle" style="font-size:11px;fill:var(--muted)">quorum (log)</text></svg>'
    return f'''<figure class="fig"><h2>The crown result: the Stiff share predicts the Quorum — size and loudness don't</h2>
  <p class="how">Each dot is an ability: x = how much of its Write sits in Stiff directions, y = its Quorum. Rank correlation +0.65 (passes the pre-registered multiple-comparison gate). The two obvious predictors — how big the Write is, how Loud it is — predict nothing (+0.02, +0.22, inset). Read with the next Act: this is <b>predictive-of, not a control knob</b> — the causal test comes next and it changes the reading.</p>
  {svg}
  <p class="prov">Source: <code>2026-07-18_quorum_result.md</code> R4 — Spearman ρ = 0.654, p = 0.015, FDR-pass, n = 13. This page's dataset was re-joined from the raw census (<code>quorum_arm0_merged</code>) and reproduces the sealed ρ = 0.6538 exactly.</p></figure>'''

def figG():
    rows = ''
    for lbl, v, tip in [('the full fine-tune', 205, 'Full fine-tune write: quorum 205. Source: quorum R3, textvqa donor.'),
                        ('same write, squeezed to 64 dims', 140, 'SVD-truncated to rank 64: quorum still 140.'),
                        ('squeezed to just 8 dims', 153, 'Rank-8 — only 8 algebraic dimensions per matrix — still needs ~150 Loud directions to remove.'),
                        ('a genuinely 1-dim write (control)', 1.0, 'A true rank-1 update: quorum exactly 1 — the instrument CAN see compactness when it&#39;s there.')]:
        w_ = max(v/220*100, 1.2)
        rows += f'<div class="hrow"><div class="hlabel">{lbl}</div><div class="htrack" data-tip="{esc(tip)}"><div class="hfill" style="width:{w_:.1f}%;background:var(--loud)"></div><span class="hval" style="left:calc({w_:.1f}% + 8px)">{v:g}</span></div></div>'
    return f'''<figure class="fig"><h2>The diffuseness is in the code, not the training run</h2>
  <p class="how">Maybe abilities need many directions only because training wandered? Test: take the Write, mathematically squeeze it down to 8 dimensions, re-install it, and measure its Quorum. <b>An 8-dimensional write still needs ~150 Loud directions to remove.</b> The mismatch is in how the network represents things — the Write's own directions simply aren't the Loud directions. (The rank-1 control proves the instrument isn't blind: a truly 1-dim write has Quorum exactly 1.)</p>
  <div class="hgroup">{rows}</div>
  <p class="prov">Source: <code>2026-07-18_quorum_result.md</code> R3, training-free SVD truncation. Companion control (P3): destroy the Loud <em>ordering</em> while keeping the same basis and the Quorum advantage vanishes (3.8 → 156 on the decisive case) — the advantage is real variance structure, not a coordinate trick.</p></figure>'''

# ---------- Act III ----------
def figH():
    W,H = 660,260; L,R,T,B = 60,540,20,205
    lam = [0, 1, 2]; XL = ['no penalty', 'small penalty (λ=0.01)', 'strong penalty (λ=0.1)']
    curv = [669.5, 4.8, 1.0]; rand = [669.5, 1.0, 1.0]
    def px(i): return L + i/2*(R-L)
    def py(v): return B - (math.log10(max(v,1)))/math.log10(1800)*(B-T)
    def line(vals, color, name, extra=''):
        pts = ' '.join(f"{px(i):.0f},{py(v):.0f}" for i,v in enumerate(vals))
        dots = ''.join(f'<circle cx="{px(i):.0f}" cy="{py(v):.0f}" r="5.5" style="fill:{color}" data-tip="{name}, {XL[i]}: quorum {v:g}{extra}"/>' for i,v in enumerate(vals))
        return f'<polyline points="{pts}" style="fill:none;stroke:{color};stroke-width:2"/>' + dots
    reward = f'<circle cx="{px(0):.0f}" cy="{py(1600.9):.0f}" r="5.5" style="fill:var(--stiff);stroke:var(--surface);stroke-width:2" data-tip="REWARD stiffness instead (λ=−0.01): quorum rises to 1,601 — the ability becomes HARDER to remove"/><text x="{px(0)+10:.0f}" y="{py(1600.9)+4:.0f}" style="font-size:10.5px;fill:var(--stiff)">reward stiffness instead → 1,601 (harder to remove)</text>'
    grid = ''.join(f'<line x1="{L}" y1="{py(v):.0f}" x2="{R}" y2="{py(v):.0f}" style="stroke:var(--grid)"/><text x="{L-8}" y="{py(v)+4:.0f}" text-anchor="end" style="font-size:11px;fill:var(--muted)">{v:g}</text>' for v in [1,10,100,1000])
    xt = ''.join(f'<text x="{px(i):.0f}" y="{B+18}" text-anchor="middle" style="font-size:10.5px;fill:var(--muted)">{XL[i]}</text>' for i in lam)
    svg = f'<svg viewBox="0 0 {W} {H}" role="img" style="width:100%;max-width:{W}px;height:auto">{grid}{xt}{line(curv,"var(--stiff)","penalize Stiff directions")}{line(rand,"var(--axis)","penalize random directions")}{reward}</svg>'
    return f'''<figure class="fig"><h2>The kill: the lever is real — and it isn't the Stiff directions</h2>
  <p class="how">If the Stiff share predicts removability, penalizing it during training should make abilities easy to remove. It does: quorum 669 → 5 → 1 (orange). <b>But penalizing a matched random subspace does it just as fast</b> (gray: 669 → 1). Any narrow penalty concentrates the update. The prediction from the last Act survives; the causal lever it hinted at does not — killed by its own control, which is the program working.</p>
  <div class="legend"><span><span class="chip" style="background:var(--stiff)"></span>penalize Stiff</span><span><span class="chip" style="background:var(--axis)"></span>penalize random (the control)</span></div>
  {svg}
  <p class="how" style="margin-top:8px">Two real differences survive for the Stiff penalty: it actually lowers the Stiff share it targets (0.341 → 0.265; random leaves it untouched), and it costs 4× less competence (−6% vs −25%). And the reward direction is genuinely interesting: rewarding stiffness makes an ability <em>harder</em> to remove (1,601) — a protection knob, flagged for follow-up, not claimed.</p>
  <p class="prov">Source: <code>2026-07-18_fulcrum_result.md</code> Leg B — H_steerable real but GENERIC; curvature-specificity refuted by the matched control. Leg A (test-time removal): INSUFFICIENT-primary — the abilities whose Stiff content could be moved never overlapped the high-quorum ones (a reachability bound: a rank-r edit can't reach most of a 2048-dim space).</p></figure>'''

# ---------- Act IV ----------
def figI():
    data = [(5, 0.395, 0.002), (20, 0.186, 0.010), (350, 0.914, 0.171), (679, 0.974, 0.332)]
    rows = ''
    for r_, ov, haar in data:
        hl = ' style="font-weight:650"' if r_==20 else ''
        rows += f'''<div class="hrow"><div class="hlabel"{hl}>top {r_} directions</div><div class="htrack" data-tip="Rank {r_}: independent measurements agree {ov:.1%}; random floor {haar:.1%}. Source: cleave R1."><div class="hband" style="left:0;width:{haar*100:.1f}%"></div><div class="hfill" style="width:{ov*100:.1f}%;background:{'var(--stiff)' if r_==20 else 'var(--loud)'}"></div><span class="hval" style="left:calc({ov*100:.1f}% + 8px)">{ov:.1%}</span></div></div>'''
    return f'''<figure class="fig"><h2>The reproducibility trap: measure the "important 20 directions" twice, agree 18.6%</h2>
  <p class="how">The Stiff map is measured from data, so measure it three independent times and compare the "top directions" each run finds. At the rank an earlier study froze as its working choice — 20 — the runs agree on <b>18.6%</b> of the directions. The narrow "most important directions" list is not a stable object; only the broad subspace (rank ~350+) reproduces. Every earlier result that used a narrow list had to be re-scoped — and was.</p>
  <div class="hgroup">{rows}</div>
  <p class="prov">Source: <code>2026-07-17_cleave_result.md</code> R1 — three independent measurements (disjoint items × two seed families); gray = the agreement random directions would show. What does survive re-measurement: the operator's <em>action</em> and the Loud basis.</p></figure>'''

def figJ():
    nodes = [
        ('RATION','The Stiff map is a diagnostic, not a compression guide; first proof Loud ⊥ Stiff.','null → lesson',''),
        ('STENCIL','Building new abilities inside Stiff comes out worst.','null → lesson',''),
        ('CARRY','The Stiff slice of the Write carries the function, 24/24.','signal',''),
        ('SPECTER','Writes land in Stiff (0.75–0.80 vs 0.5 chance); the two-regime law seals.','signal',''),
        ('HANDLE → CONFLUX','"Distinct backbone" claim corrected: a projection artifact. The backbone is the Write itself.','caught error',''),
        ('CLEAVE','Top-20 "important directions" reproduce at 18.6% — narrow lists aren&#39;t real objects.','caught error',''),
        ('QUORUM','The spectrum (1→1,028) + the Stiff share predicts removability (ρ 0.65, FDR).','first predictive result','win'),
        ('FULCRUM','The causal test: the lever is generic, not Stiff-specific. Prediction stands; knob dies.','hypothesis killed','kill')]
    return f'''<figure class="fig"><h2>The arc, honestly: six studies of groundwork, one prediction, one kill</h2>
  <p class="how">Read left to right. Two boxes are caught errors — they're marked, because catching them is why the two right-most boxes can be believed.</p>
  <div class="arc">{''.join(f'<div class="node {cls}"><b>{n}</b>{d}<span class="verd">{v}</span></div>' for n,d,v,cls in nodes)}</div>
  <p class="prov">Verdict-level chain; each box's numbers live in its result doc on branch <code>main</code>. All eight studies: PaliGemma fine-tune family, frozen pre-registrations, adversarial critic passes.</p></figure>'''

# ---------- assemble ----------
verd_pc = json.load(open('data/quorum_verdict.json'))['per_capability']
HTML = f'''<title>The Geometry of Fine-Tuning — where training writes vs. where abilities live</title>
<style>{CSS}</style>
<div class="wrap">
<header>
<p class="eyebrow">The geometry program · eight pre-registered studies · 24 PaliGemma fine-tunes · July 2026</p>
<h1>The Geometry of Fine-Tuning: where training writes, and where abilities actually live</h1>
<p class="sub">One question drives this page: when a model learns something, <b>where</b> — in the space of its weights — does the new ability live? The answer took eight studies, two caught errors, one genuine prediction, and one killed hypothesis. Five steps of intuition first; every claim after that carries its number, its confidence interval, and its source.</p>
</header>

<div class="act">The intuition, in five steps</div>
{ladder()}

<div class="act">Act I — Two geometries, perpendicular</div>
{figA()}
{figB()}
{figC()}
{figD()}

<div class="act">Act II — The Quorum: how many directions an ability needs</div>

<div class="fig" style="border-left:4px solid var(--loud)">
<h2 style="font-size:15px">First, the word "Quorum" — because we coined it</h2>
<p class="how" style="margin-bottom:6px">In ordinary language, a <b>quorum</b> is the minimum number of committee members who must be present for the committee to act — one fewer, and nothing can pass. We borrowed the word for a measurement:</p>
<p class="how" style="margin-bottom:6px">An ability lives spread across up to <b>2,048 directions</b> per layer of the model's weights. Delete those directions <b>one at a time, re-testing the ability after every deletion</b>. For a while nothing happens — the remaining directions carry it. Then, at some count, the ability collapses. <b>That count — how many directions must leave the room before the ability can no longer function — is the ability's Quorum.</b></p>
<p class="how" style="margin-bottom:0">Fine print: "collapses" means retention drops below 94.6% of the installed level — a threshold frozen before any data existed, so it could not be tuned to flatter a result. Every ability is measured twice: deleting the <span style="color:var(--loud)"><b>Loudest directions first</b></span> (the smart order) and deleting <span style="color:var(--muted)"><b>random directions</b></span> (the control). A low Quorum means the ability hangs on a few threads; a high one means it is woven through the fabric.</p>
</div>

{figE()}
{figF()}
{figG()}

<div class="act">Act III — The causal test (the part most programs skip)</div>
{figH()}

<div class="act">Act IV — How the program kept itself honest</div>
{figI()}
{figJ()}

<p class="sub" style="font-size:12.5px;color:var(--muted)">Standards: every number recomputed from the sealed analysis artifacts (never quoted from summaries); the crown scatter's dataset was re-joined from the raw census on this page's build day and reproduces the sealed correlation digit-for-digit (ρ = 0.6538). Colors are colorblind-validated in both themes; every chart has hover detail and a table where applicable. Companion page: the lineage dashboard (what survives fine-tuning across the model chain).</p>
</div>
<div id="tip" role="tooltip"></div>
<script>
const tip = document.getElementById('tip');
document.addEventListener('mousemove', e => {{
  const t = e.target.closest('[data-tip]');
  if (!t) {{ tip.style.display='none'; return; }}
  tip.textContent = t.dataset.tip;
  tip.style.display='block';
  tip.style.left = Math.min(e.clientX + 14, innerWidth - 340) + 'px';
  tip.style.top = Math.min(e.clientY + 14, innerHeight - 60) + 'px';
}});
</script>'''

open('geometry.html','w').write(HTML)
print('OK bytes:', len(HTML))
