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
.predict{background:var(--surface);border:1px dashed var(--axis);border-radius:8px;padding:10px 14px}
.predict summary{font-size:13px;color:var(--ink);font-weight:600}
.predict p{font-size:13px;color:var(--ink2);margin:8px 0 0;max-width:78ch}
.schem{display:inline-block;font-size:10px;letter-spacing:.05em;text-transform:uppercase;border:1px solid var(--axis);border-radius:99px;padding:1px 8px;color:var(--ink2);margin-left:8px;vertical-align:2px}
.toyrow{display:flex;gap:22px;flex-wrap:wrap;align-items:flex-start}
.toyui{display:flex;flex-direction:column;gap:10px;min-width:240px;flex:1}
.toyui button{font:inherit;font-size:12.5px;padding:6px 10px;border-radius:6px;border:1px solid var(--axis);background:var(--surface);color:var(--ink);cursor:pointer;text-align:left}
.toyui button:hover{border-color:var(--ink)}
.meter{height:14px;border-radius:3px;background:var(--grid);overflow:hidden}
.meter i{display:block;height:100%;background:var(--neut);transition:width .3s}
.mlabel{font-size:11.5px;color:var(--ink2);margin-bottom:3px}
#toy{border:1px solid var(--grid);border-radius:8px;background:var(--surface);touch-action:none;max-width:100%}
.qanim{display:flex;gap:4px;align-items:flex-end;margin:8px 0}
.qanim i{width:14px;height:40px;border-radius:2px;background:var(--loud);animation:qdel 9s linear infinite}
@keyframes qdel{0%{opacity:1}100%{opacity:1}}
@media (prefers-reduced-motion: reduce){.qanim i,.qmeter i{animation:none !important}}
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
             ('Step 4','The surprise (stated carefully)', s4, 'In 2,048 dimensions almost everything is nearly perpendicular by chance alone — so that&#39;s not the finding. The finding is what deviates from chance: the Write leans INTO Stiff, the learning signal leans INTO Loud, and the Stiffest directions tend to be among the quietest. See the warning box below.'),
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
<p class="sub"><b>Start with the puzzle.</b> You fine-tune a model and it learns to answer questions about documents. That new skill now exists physically — as a pattern spread across roughly 2,048 directions of change per layer of the network's weights. So: could you point at it? If you had a scalpel that removes one direction at a time, how many cuts before the skill dies — one? a hundred? all of them? And could you have <em>predicted</em> that number before cutting? Eight studies, two caught errors, one real prediction and one killed hypothesis later, this page has the answers. Five steps of intuition first; every claim after them carries its number, its confidence interval, and its source.</p>
</header>

<div class="act">The intuition, in five steps</div>
{ladder()}
<!--HIGHDIM-->

<!--PRED1-->
<div class="act">Act I — Two geometries, measured against chance</div>
{figA()}
{figB()}
{figC()}
{figD()}
<!--TOY-->

<!--PRED2-->
<div class="act">Act II — The Quorum: how many directions an ability needs</div>

<div class="fig" style="border-left:4px solid var(--loud)">
<h2 style="font-size:15px">First, the word "Quorum" — because we coined it</h2>
<p class="how" style="margin-bottom:6px">In ordinary language, a <b>quorum</b> is the minimum number of committee members who must be present for the committee to act — one fewer, and nothing can pass. We borrowed the word for a measurement:</p>
<p class="how" style="margin-bottom:6px">An ability lives spread across up to <b>2,048 directions</b> per layer of the model's weights. Delete those directions <b>one at a time, re-testing the ability after every deletion</b>. For a while nothing happens — the remaining directions carry it. Then, at some count, the ability collapses. <b>That count — how many directions must leave the room before the ability can no longer function — is the ability's Quorum.</b></p>
<p class="how" style="margin-bottom:0">Fine print: "collapses" means retention drops below 94.6% of the installed level — a threshold frozen before any data existed, so it could not be tuned to flatter a result. Every ability is measured twice: deleting the <span style="color:var(--loud)"><b>Loudest directions first</b></span> (the smart order) and deleting <span style="color:var(--muted)"><b>random directions</b></span> (the control). A low Quorum means the ability hangs on a few threads; a high one means it is woven through the fabric.</p>
</div>

<!--QANIM-->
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

# ---------- 3b1b layer: prediction beats, high-dim warning, 2D toy, quorum animation ----------
HIGHDIM = '''<div class="fig" style="border-left:4px solid var(--stiff)">
<h2 style="font-size:15px">A warning your 3D intuition needs before anything else</h2>
<p class="how" style="margin-bottom:6px">In three dimensions, two random arrows are usually at a noticeable angle. In 2,048 dimensions the opposite is true: <b>almost any two unrelated direction-sets are already nearly perpendicular, by chance alone</b>. So "Loud and Stiff are perpendicular" is not, by itself, a finding — chance predicts it.</p>
<p class="how" style="margin-bottom:0">That is why every measurement on this page is stated <b>against a random baseline</b> (the gray bands in the figures): the findings are the <em>deviations</em> from chance. Three of them: the Write leans <b>into</b> Stiff (0.80 on a scale where random = 0.50) · the learning signal leans <b>into</b> Loud (26× chance) · and the Stiffest directions tend to be among the <em>quietest</em> — the two orderings run against each other. Whenever a figure below surprises you, check the gray band first: that is what "nothing going on" would look like.</p>
</div>'''

PRED1 = '''<details class="predict"><summary>Pause — make a guess first: where does training write?</summary>
<p>The model has directions where a tiny nudge barely matters (floppy) and directions where a tiny nudge changes behavior a lot (Stiff). If you were designing the learning process, where should the updates go? Most people guess the <em>safe, floppy</em> directions — plenty of room, no damage. Gradient descent should also seem to favor wherever the learning signal is biggest. Hold your guess; the first two figures below give the measured answer, and the combination is stranger than either guess.</p></details>'''

PRED2 = '''<details class="predict"><summary>Pause — guess again: how many cuts does an ability survive?</summary>
<p>An ability was installed by a fine-tune whose Write spans up to 2,048 directions per layer. You now delete directions one at a time, most-important-first. How many deletions until the ability breaks — and is that number roughly the SAME for every ability (a "storage size" of neural networks), or wildly different per ability? Nearly every intuition in the literature assumes some characteristic size. Hold that thought through the definition below, then look at the spectrum.</p></details>'''

TOY = '''<figure class="fig"><h2>Feel it: the whole Act in one toy<span class="schem">schematic — 2 of 2,048 dims, mechanics not data</span></h2>
<p class="how">This cartoon has exactly one Loud direction (blue) and one Stiff direction (orange), drawn perpendicular. The black arrow is the Write — <b>drag it</b>, or use the buttons. The ellipse shows sensitivity: movement along Stiff changes behavior a lot. Now do the two surgeries and watch the meters: <b>delete the Loud component — the big one — and the ability barely notices. Delete the small Stiff component and the ability dies.</b> Size lies; direction decides. That is CARRY's 24/24 and the reason "how big is the update" predicts nothing anywhere on this page.</p>
<div class="toyrow">
<canvas id="toy" width="340" height="340"></canvas>
<div class="toyui">
<div><div class="mlabel">Size of the Write (what a norm-based method sees)</div><div class="meter"><i id="m_size" style="width:100%"></i></div></div>
<div><div class="mlabel">Ability retained (what actually matters)</div><div class="meter"><i id="m_abl" style="width:100%"></i></div></div>
<div class="mlabel" id="toyread"></div>
<button id="b_loud">Delete the Loud component (the big one)</button>
<button id="b_stiff">Delete the Stiff component (the small one)</button>
<button id="b_reset">Reset</button>
</div></div>
<p class="prov">Schematic. The real, high-dimensional versions of these two clicks are Act I's measurements: the Stiff slice carries function 24/24 while holding a chance-level share of size (<code>carry</code>); removal experiments are Act II (<code>quorum</code>).</p></figure>
<script>
(() => {
const cv = document.getElementById('toy'); if (!cv) return;
const ctx = cv.getContext('2d');
const C = 170, ANG = -0.35;
const ul = [Math.cos(ANG), Math.sin(ANG)], us = [-Math.sin(ANG), Math.cos(ANG)];
const w0 = {l: 120, s: 62};
let w = {...w0};
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || '#888';
function draw() {
  ctx.clearRect(0,0,340,340);
  ctx.save(); ctx.translate(C,C);
  ctx.strokeStyle = css('--stiff'); ctx.globalAlpha = .35; ctx.beginPath();
  ctx.ellipse(0,0,46,122,ANG+Math.PI/2,0,7); ctx.stroke(); ctx.globalAlpha = 1;
  const axis = (u,color,lbl) => { ctx.strokeStyle=color; ctx.setLineDash([5,4]); ctx.beginPath();
    ctx.moveTo(-u[0]*150,-u[1]*150); ctx.lineTo(u[0]*150,u[1]*150); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle=color; ctx.font='11px system-ui'; ctx.fillText(lbl, u[0]*152-14, u[1]*152+4); };
  axis(ul, css('--loud'), 'Loud'); axis(us, css('--stiff'), 'Stiff');
  const wx = w.l*ul[0]+w.s*us[0], wy = w.l*ul[1]+w.s*us[1];
  const proj = (k,u,color) => { ctx.strokeStyle=color; ctx.lineWidth=2.5; ctx.globalAlpha=.8;
    ctx.beginPath(); ctx.moveTo(0,0); ctx.lineTo(k*u[0],k*u[1]); ctx.stroke(); ctx.globalAlpha=1; };
  proj(w.l, ul, css('--loud')); proj(w.s, us, css('--stiff'));
  ctx.strokeStyle = css('--ink'); ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(0,0); ctx.lineTo(wx,wy); ctx.stroke();
  const a = Math.atan2(wy,wx);
  ctx.beginPath(); ctx.moveTo(wx,wy);
  ctx.lineTo(wx-10*Math.cos(a-.4), wy-10*Math.sin(a-.4));
  ctx.lineTo(wx-10*Math.cos(a+.4), wy-10*Math.sin(a+.4));
  ctx.closePath(); ctx.fillStyle = css('--ink'); ctx.fill();
  ctx.lineWidth = 1; ctx.restore();
  const size = Math.hypot(w.l,w.s)/Math.hypot(w0.l,w0.s);
  const abl = Math.pow(Math.abs(w.s)/w0.s, 2);
  document.getElementById('m_size').style.width = (size*100).toFixed(0)+'%';
  const mi = document.getElementById('m_abl'); mi.style.width = (Math.min(abl,1)*100).toFixed(0)+'%';
  mi.style.background = abl > .5 ? css('--neut') : css('--stiff');
  const tot = Math.abs(w.l)+Math.abs(w.s) || 1;
  document.getElementById('toyread').textContent =
    'Write size: ' + (size*100).toFixed(0) + '% · ability: ' + (Math.min(abl,1)*100).toFixed(0) +
    '% · Loud share of size: ' + (100*Math.abs(w.l)/tot).toFixed(0) + '%';
}
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
let anim = null;
function go(target) {
  if (anim) clearInterval(anim);
  if (reduce) { w = {...target}; draw(); return; }
  const from = {...w}; let t = 0;
  anim = setInterval(() => { t += 0.08; const e = t>=1?1:1-Math.pow(1-t,3);
    w = {l: from.l+(target.l-from.l)*e, s: from.s+(target.s-from.s)*e}; draw();
    if (t >= 1) { clearInterval(anim); anim = null; } }, 16);
}
document.getElementById('b_loud').onclick  = () => go({l: 0, s: w.s});
document.getElementById('b_stiff').onclick = () => go({l: w.l, s: 0});
document.getElementById('b_reset').onclick = () => go({...w0});
let dragging = false;
const set = e => { const r = cv.getBoundingClientRect();
  const x = e.clientX-r.left-C, y = e.clientY-r.top-C;
  w = {l: x*ul[0]+y*ul[1], s: x*us[0]+y*us[1]}; draw(); };
cv.addEventListener('pointerdown', e => { dragging = true; set(e); });
addEventListener('pointermove', e => dragging && set(e));
addEventListener('pointerup', () => dragging = false);
draw();
})();
</script>'''

QANIM = '''<div class="fig"><h2 style="font-size:15px">Watch one measurement<span class="schem">schematic loop — real crossing points are the figure below</span></h2>
<p class="how" style="margin-bottom:6px">Fourteen directions, deleted left to right, loudest first. The ability meter ignores cut after cut — the remaining directions carry it — then collapses. The count at the collapse is the Quorum.</p>
<div class="qanim" id="qbars"></div>
<div><div class="mlabel">ability</div><div class="meter" style="max-width:262px"><i id="qmeter" style="width:100%"></i></div></div>
<script>
(() => {
const bars = document.getElementById('qbars'), meter = document.getElementById('qmeter');
for (let i = 0; i < 14; i++) { const b = document.createElement('i'); b.style.animation='none'; bars.appendChild(b); }
const N = 9;
if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
  [...bars.children].forEach((b,i) => b.style.opacity = i < N ? .15 : 1);
  meter.style.width = '8%'; meter.style.background = getComputedStyle(document.documentElement).getPropertyValue('--stiff');
  return;
}
let k = 0;
setInterval(() => {
  k = (k + 1) % 16;
  [...bars.children].forEach((b,i) => b.style.opacity = (k > i) ? .15 : 1);
  const alive = k < N;
  meter.style.width = (alive ? 100 - k*4 : (k >= 15 ? 100 : 8)) + '%';
  meter.style.background = getComputedStyle(document.documentElement).getPropertyValue(alive || k >= 15 ? '--neut' : '--stiff');
}, 600);
})();
</script></div>'''

HTML = HTML.replace('<!--HIGHDIM-->', HIGHDIM).replace('<!--PRED1-->', PRED1)
HTML = HTML.replace('<!--TOY-->', TOY).replace('<!--PRED2-->', PRED2).replace('<!--QANIM-->', QANIM)
open('geometry.html','w').write(HTML)
print('3b1b layer in — bytes:', len(HTML))

# ---------- math background interlude ----------
MATHBG = '''<div class="act">Interlude — the math behind "Loud", "Stiff" and "energy", carefully</div>
<figure class="fig"><h2>Chapter 1 — "Loud" is variance, and variance is an ellipse</h2>
<p class="how">Feed the model many inputs and watch one layer: its activations form a <b>cloud of points</b> in that layer's space. Pick any direction, project the cloud onto it, and take the mean squared spread — one number, the cloud's <b>energy</b> along that direction ("energy" in the signal-processing sense: a sum of squares). Now rotate the direction and re-measure: the energy traces out an <b>ellipse</b>. Its long axis is the Loudest direction. That ellipse IS the matrix Σ = average of x·xᵀ; its axes are the eigenvectors, the axis lengths the eigenvalues. "Loud directions" = the top of this spectrum — nothing more exotic than un-centered PCA.</p>
<p class="how">This is also all "share of energy" ever means later: squared lengths split cleanly across perpendicular directions (Pythagoras), so "35% of the Write's energy sits in Stiff directions" = the squared length of its Stiff-aligned component over its total squared length.</p></figure>

<figure class="fig"><h2>Chapter 2 — "Stiff" is a different experiment with the same shape of answer</h2>
<p class="how">Forget the cloud. Now <b>push</b>: nudge the layer's state along a direction by a tiny ε and measure how much the model's <em>output</em> changes — through the entire rest of the network. That response is again a quadratic form (the curvature operator F, the Gauss–Newton / Fisher shape of the loss bowl), so rotating the push direction traces a <b>second ellipse</b>. Same geometry, different question: <b>Loud asks what the data does here. Stiff asks what a push would break downstream.</b> A drum: Loud is where the head vibrates when the band plays; Stiff is where the head resists your finger. Nothing forces the two ellipses to share axes.</p>
<div class="toyrow">
<canvas id="mth" width="320" height="320"></canvas>
<div class="toyui">
<div class="mlabel">Rotate the direction; each mode traces its ellipse.<span class="schem">schematic</span></div>
<input type="range" id="mth_t" min="0" max="180" value="20" style="width:100%">
<button id="mm_loud">Mode: measure Loudness (project the cloud)</button>
<button id="mm_stiff">Mode: measure Stiffness (push, watch the output)</button>
<button id="mm_both">Show both ellipses</button>
<div><div class="mlabel" id="mth_read"></div><div class="meter"><i id="mth_m" style="width:40%"></i></div></div>
</div></div>
<p class="prov">Schematic (2 dimensions). The real operators: Σ from residual-stream activations; F measured by pushing tiny perturbations through the full model (<code>specter</code>, gated spectral completion, fp32-certified). Both live in ~2,048 dimensions per layer.</p></figure>

<figure class="fig"><h2>Chapter 3 — the kicker: depth is what separates them</h2>
<p class="how">For a <b>single linear layer</b>, the math forces the two ellipses together: sensitivity to a nudge is proportional to input variance — in a shallow world, <b>Stiff and Loud are the same ellipse</b>. What separates them is everything downstream: F is Σ <em>as reweighted by the rest of the network</em> — Stiffness is Loudness after all later layers have had their say.</p>
<p class="how">So the measured anti-alignment (Act I: the Stiffest directions are among the quietest) is not a curiosity about two unrelated bases. It says the network's downstream routing <b>turns its local volume down</b>: the signals that are biggest inside a layer are largely muted by what follows, and the directions the output truly depends on are locally quiet. This paragraph is the <em>definitional reading</em> of the two operators — the empirical content is Act I's band-beating numbers, not this prose.</p>
<details><summary>the formal glossary — page word → precise object</summary><table>
<tr><th>page word</th><th>precise object</th><th>measured by</th></tr>
<tr><td>Loud directions</td><td>top eigenvectors of Σ = E[x xᵀ] (activation second-moment; un-centered PCA / "energy basis")</td><td>residual-stream statistics (house instruments)</td></tr>
<tr><td>Stiff directions</td><td>top eigenvectors of the Gauss–Newton/Fisher curvature operator F̄ (the "susceptibility" operator Q)</td><td><code>specter</code>: perturbations pushed through the full model; spectral completion gated, fp32-certified</td></tr>
<tr><td>energy / energy share</td><td>‖P<sub>S</sub>·ΔW‖²⁄‖ΔW‖² — Pythagorean fraction of squared length in subspace S</td><td><code>carry</code>, <code>quorum</code> footprints</td></tr>
<tr><td>the Write</td><td>ΔW = W_finetuned − W_base, per weight matrix</td><td>weight diff, banked per fine-tune</td></tr>
<tr><td>Quorum</td><td>n★ — smallest removal rank at which retention &lt; 0.946 (threshold frozen pre-data)</td><td><code>quorum</code> removal ladders</td></tr>
</table></details></figure>
<script>
(() => {
const cv = document.getElementById('mth'); if (!cv) return;
const ctx = cv.getContext('2d'), C = 160;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || '#888';
const AL = -0.35, AS = AL + Math.PI/2;
const E  = t => 110*Math.pow(Math.cos(t-AL),2) + 32*Math.pow(Math.sin(t-AL),2);
const S  = t => 110*Math.pow(Math.cos(t-AS),2) + 32*Math.pow(Math.sin(t-AS),2);
let seed = 7; const rnd = () => (seed = (seed*16807) % 2147483647) / 2147483647 - 0.5;
const cloud = [];
for (let i = 0; i < 60; i++) { const a = rnd()*2.6, b = rnd()*0.9;
  cloud.push([a*110*Math.cos(AL) - b*32*Math.sin(AL), a*110*Math.sin(AL) + b*32*Math.cos(AL)]); }
let mode = 'loud';
function polar(f, color) { ctx.strokeStyle = color; ctx.globalAlpha = .6; ctx.beginPath();
  for (let d = 0; d <= 360; d += 4) { const t = d*Math.PI/180, r = f(t);
    const x = C + r*Math.cos(t), y = C + r*Math.sin(t);
    d ? ctx.lineTo(x,y) : ctx.moveTo(x,y); }
  ctx.stroke(); ctx.globalAlpha = 1; }
function draw() {
  ctx.clearRect(0,0,320,320);
  const t = document.getElementById('mth_t').value * Math.PI/180;
  if (mode !== 'stiff') { ctx.fillStyle = css('--muted'); ctx.globalAlpha = .55;
    cloud.forEach(p => { ctx.beginPath(); ctx.arc(C+p[0], C+p[1], 2.4, 0, 7); ctx.fill(); }); ctx.globalAlpha = 1; }
  if (mode === 'loud' || mode === 'both') polar(E, css('--loud'));
  if (mode === 'stiff' || mode === 'both') polar(S, css('--stiff'));
  ctx.strokeStyle = css('--ink'); ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(C - 150*Math.cos(t), C - 150*Math.sin(t));
  ctx.lineTo(C + 150*Math.cos(t), C + 150*Math.sin(t)); ctx.stroke(); ctx.lineWidth = 1;
  const v = (mode === 'stiff' ? S(t) : E(t)) / 110;
  document.getElementById('mth_m').style.width = (v*100).toFixed(0) + '%';
  document.getElementById('mth_m').style.background = mode === 'stiff' ? css('--stiff') : css('--loud');
  document.getElementById('mth_read').textContent =
    (mode === 'stiff' ? 'Stiffness (output wobble per unit push): ' : 'Loudness (mean squared projection): ') + (v*100).toFixed(0) + '% of max' + (mode === 'both' ? ' — note the two long axes disagree' : '');
}
document.getElementById('mth_t').addEventListener('input', draw);
document.getElementById('mm_loud').onclick  = () => { mode = 'loud'; draw(); };
document.getElementById('mm_stiff').onclick = () => { mode = 'stiff'; draw(); };
document.getElementById('mm_both').onclick  = () => { mode = 'both'; draw(); };
draw();
})();
</script>'''
HTML = HTML.replace('<div class="act">Act II — The Quorum', MATHBG + '\n<div class="act">Act II — The Quorum')
open('geometry.html','w').write(HTML)
print('mathbg in — bytes:', len(HTML))

# ---------- interactivity pass 2: live demos + guess buttons ----------
ANGLE = '''<div class="toyrow" style="margin-top:12px">
<canvas id="hd" width="320" height="130"></canvas>
<div class="toyui">
<div class="mlabel">Live demo — 300 freshly random direction-pairs, real sampling:<br>angle between two random directions in dimension d</div>
<input type="range" id="hd_d" min="0" max="6" value="0" style="width:100%">
<div class="mlabel" id="hd_read"></div>
<button id="hd_re">Resample</button>
</div></div>'''

ANGLE_JS = '''<script>
(() => {
const cv = document.getElementById('hd'); if (!cv) return;
const ctx = cv.getContext('2d');
const DIMS = [2, 4, 8, 32, 128, 512, 2048];
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || '#888';
const gauss = () => { let u = 0, v = 0; while (!u) u = Math.random(); while (!v) v = Math.random();
  return Math.sqrt(-2*Math.log(u)) * Math.cos(2*Math.PI*v); };
function run() {
  const d = DIMS[document.getElementById('hd_d').value];
  const bins = new Array(18).fill(0);
  for (let k = 0; k < 300; k++) {
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < d; i++) { const a = gauss(), b = gauss(); dot += a*b; na += a*a; nb += b*b; }
    const ang = Math.acos(Math.min(1, Math.abs(dot)/Math.sqrt(na*nb))) * 180/Math.PI;
    bins[Math.min(17, Math.floor(ang/5))]++;
  }
  ctx.clearRect(0,0,320,130);
  ctx.strokeStyle = css('--axis'); ctx.beginPath(); ctx.moveTo(10,110); ctx.lineTo(310,110); ctx.stroke();
  ctx.fillStyle = css('--loud');
  bins.forEach((b,i) => ctx.fillRect(10 + i*16.7, 110 - b*0.9, 14, b*0.9));
  ctx.fillStyle = css('--muted'); ctx.font = '10px system-ui';
  [0,45,90].forEach(a => ctx.fillText(a + '°', 6 + a/90*300 - (a?8:0), 124));
  document.getElementById('hd_read').textContent = 'd = ' + d + (d < 5 ? ' — angles all over the place' :
    d < 100 ? ' — already crowding toward 90°' : ' — essentially everything is perpendicular');
}
document.getElementById('hd_d').addEventListener('input', run);
document.getElementById('hd_re').onclick = run;
run();
})();
</script>'''

def quiz(qid, question, opts, correct, reveal):
    btns = ''.join(f'<button data-q="{qid}" data-i="{i}">{o}</button>' for i, o in enumerate(opts))
    return ('<div class="fig quizbox" id="' + qid + '"><h2 style="font-size:15px">Guess first: ' + question + '</h2>'
            '<div class="toyui" style="max-width:560px">' + btns + '</div>'
            '<p class="how qreveal" style="display:none;margin-top:10px" data-correct="' + str(correct) + '">' + reveal + '</p></div>')

QUIZ1 = quiz('q1', 'where do fine-tuning&#39;s weight changes end up?',
  ['In safe, floppy directions — plenty of room, nothing breaks',
   'In the Loud directions — go where the signal is',
   'In the Stiff directions — where a nudge matters most'], 2,
  '<b>Measured: the Stiff directions</b> (0.80 on a scale where random = 0.50 — first figure below). Most people pick one of the first two — and the second isn&#39;t crazy, because the learning <em>signal</em> really does concentrate in Loud (26×, second figure). Updates chase the signal in Loud yet accumulate in Stiff. That tension is Act I.')

QUIZ2 = quiz('q2', 'how many smart deletions does an ability survive?',
  ['About the same number for every ability — a storage constant',
   'Almost always just a handful',
   'It varies per ability by a factor of ~1,000'], 2,
  '<b>Measured: a ~1,000× range</b> — from 1.3 deletions (diagram Q&amp;A) to 1,028 (general visual Q&amp;A), median 91, a smooth continuum. The "storage constant" intuition is the one the spectrum below kills.')

QUIZ_JS = '''<script>
document.addEventListener('click', e => {
  const b = e.target.closest('.quizbox button'); if (!b) return;
  const box = b.closest('.quizbox');
  const rev = box.querySelector('.qreveal');
  const correct = +rev.dataset.correct;
  box.querySelectorAll('button').forEach((x,i) => {
    x.style.borderColor = i === correct ? 'var(--neut)' : (x === b ? 'var(--stiff)' : 'var(--axis)');
    x.style.borderWidth = (i === correct || x === b) ? '2px' : '1px';
    if (i === correct) x.innerHTML += ' &nbsp;✓ measured';
    else if (x === b) x.innerHTML += ' &nbsp;← your guess';
    x.disabled = true; x.style.opacity = 1;
  });
  rev.style.display = 'block';
}, {once: false});
</script>'''

MORPH = '''<div class="toyrow" style="margin-top:6px">
<canvas id="mo" width="300" height="200"></canvas>
<div class="toyui">
<div class="mlabel">Turn the downstream layers on:<span class="schem">schematic</span></div>
<input type="range" id="mo_s" min="0" max="100" value="0" style="width:100%">
<div class="mlabel" id="mo_read"></div>
</div></div>
<script>
(() => {
const cv = document.getElementById('mo'); if (!cv) return;
const ctx = cv.getContext('2d');
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || '#888';
const AL = -0.35;
function draw() {
  const s = document.getElementById('mo_s').value / 100;
  ctx.clearRect(0,0,300,200);
  ctx.save(); ctx.translate(150,100);
  ctx.strokeStyle = css('--loud'); ctx.globalAlpha = .8;
  ctx.beginPath(); ctx.ellipse(0,0,85,26,AL,0,7); ctx.stroke();
  ctx.strokeStyle = css('--stiff'); ctx.lineWidth = 2;
  ctx.beginPath(); ctx.ellipse(0,0,85-30*s,26+30*s,AL + s*Math.PI/2,0,7); ctx.stroke();
  ctx.restore(); ctx.lineWidth = 1; ctx.globalAlpha = 1;
  document.getElementById('mo_read').textContent = s < .05
    ? 'One linear layer, no depth: Stiff (orange) = Loud (blue), provably.'
    : s < .95 ? 'Adding depth: downstream layers reweight what a push can reach…'
    : 'The measured deep network: Stiff has rotated ~90° away from Loud.';
}
document.getElementById('mo_s').addEventListener('input', draw);
draw();
})();
</script>'''

FEET = """cloud.forEach(p => { ctx.beginPath(); ctx.arc(C+p[0], C+p[1], 2.4, 0, 7); ctx.fill();
      const k = p[0]*Math.cos(t) + p[1]*Math.sin(t);
      ctx.fillRect(C + k*Math.cos(t) - 1.5, C + k*Math.sin(t) - 1.5, 3, 3); }); ctx.globalAlpha = 1; }"""

HTML = HTML.replace('would look like.</p>' + chr(10) + '</div>', 'would look like.</p>' + ANGLE + ANGLE_JS + '</div>')
HTML = HTML.replace(PRED1, QUIZ1).replace(PRED2, QUIZ2)
HTML = HTML.replace('not this prose.</p>', 'not this prose.</p>' + MORPH)
HTML = HTML.replace("cloud.forEach(p => { ctx.beginPath(); ctx.arc(C+p[0], C+p[1], 2.4, 0, 7); ctx.fill(); }); ctx.globalAlpha = 1; }", FEET)
HTML = HTML + QUIZ_JS
open('geometry.html','w').write(HTML)
import re as _re
assert 'id="hd"' in HTML and 'quizbox' in HTML and 'id="mo"' in HTML, 'insertion failed'
print('interactive pass 2 in — bytes:', len(HTML))

# ---------- Chapter 1 rebuilt as a staged 3b1b scene ----------
CH1 = '''<figure class="fig"><h2>Chapter 1 — "Loud" is variance, and variance is an ellipse</h2>
<p class="how">Watch it happen instead of reading it: press <b>Play</b> (or step through the stages). Drag on the canvas at any time to steer the direction yourself.</p>
<div class="toyrow">
<canvas id="c1" width="420" height="340"></canvas>
<div class="toyui">
<button id="c1_all">▶ Play all four stages</button>
<button data-st="1">1 · Inputs stream in as a cloud</button>
<button data-st="2">2 · Project the cloud onto a direction</button>
<button data-st="3">3 · Sweep the direction, keep score</button>
<button data-st="4">4 · The ellipse — and its axes</button>
<div><div class="mlabel">energy along the current direction</div><div class="meter"><i id="c1_m" style="width:50%"></i></div></div>
<div class="mlabel" id="c1_cap" style="min-height:58px"></div>
</div></div>
<p class="how" style="margin-top:8px">That is the whole definition. The ellipse drawn in stage 4 is computed from the exact sample covariance of these very dots — it is not decorative. Its axes are the <b>eigenvectors</b> of Σ = average of x·xᵀ; the squared axis lengths are the <b>energies</b> (eigenvalues). "Loud directions" = the long axes. And "energy share" is just Pythagoras: squared lengths split cleanly across perpendicular axes. In the real layer, the same construction runs in 2,048 dimensions — the faint bars in stage 4 sketch what that eigenvalue ladder looks like.</p></figure>
<script>
(() => {
const cv = document.getElementById('c1'); if (!cv) return;
const ctx = cv.getContext('2d'), CX = 185, CY = 170;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || '#888';
let seed = 42; const rnd = () => { seed = (seed*16807) % 2147483647; return seed/2147483647 - 0.5; };
const AL = -0.35, pts = [];
for (let i = 0; i < 70; i++) { const a = rnd()*2.35, b = rnd()*0.8;
  pts.push([a*95*Math.cos(AL) - b*30*Math.sin(AL), a*95*Math.sin(AL) + b*30*Math.cos(AL)]); }
const n = pts.length;
let sxx = 0, sxy = 0, syy = 0;
pts.forEach(p => { sxx += p[0]*p[0]/n; sxy += p[0]*p[1]/n; syy += p[1]*p[1]/n; });
const tr = sxx + syy, det = sxx*syy - sxy*sxy, disc = Math.sqrt(tr*tr/4 - det);
const l1 = tr/2 + disc, l2 = tr/2 - disc;
const eang = Math.atan2(l1 - sxx, sxy);
const E = t => { const c = Math.cos(t), s = Math.sin(t); return sxx*c*c + 2*sxy*c*s + syy*s*s; };
const CAP = ['',
 'Inputs stream through the layer — each lands as one point. This cloud is what the layer actually sees.',
 'Every point drops onto the chosen line. The beads are the cloud as seen from that direction; their spread is the ENERGY along it. Drag to change direction — watch the spread breathe.',
 'Sweep the direction and keep score: the spread at every angle, drawn as a radius, traces a shape\\u2026',
 '\\u2026the ellipse that hugs the cloud (computed from these exact dots). Long axis = the Loud direction. Axes = eigenvectors; squared lengths = energies. Real layers: 2,048 of these.'];
let stage = 1, shown = 0, theta = 0.35, sweep = null, trail = [];
function draw() {
  ctx.clearRect(0,0,420,340);
  ctx.save(); ctx.translate(CX, CY);
  ctx.fillStyle = css('--muted'); ctx.globalAlpha = .6;
  for (let i = 0; i < shown; i++) { ctx.beginPath(); ctx.arc(pts[i][0], pts[i][1], 2.6, 0, 7); ctx.fill(); }
  ctx.globalAlpha = 1;
  if (stage >= 3 && trail.length) { ctx.strokeStyle = css('--loud'); ctx.globalAlpha = .45; ctx.beginPath();
    trail.forEach((q,i) => { const [t,r] = q; const x = r*Math.cos(t), y = r*Math.sin(t);
      i ? ctx.lineTo(x,y) : ctx.moveTo(x,y); });
    ctx.stroke();
    ctx.beginPath();
    trail.forEach((q,i) => { const [t,r] = q; i ? ctx.lineTo(-r*Math.cos(t), -r*Math.sin(t)) : ctx.moveTo(-r*Math.cos(t), -r*Math.sin(t)); });
    ctx.stroke(); ctx.globalAlpha = 1; }
  if (stage >= 4) {
    ctx.strokeStyle = css('--loud'); ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.ellipse(0, 0, Math.sqrt(l1), Math.sqrt(l2), eang, 0, 7); ctx.stroke();
    const ax = (len, ang, color, lbl) => { ctx.strokeStyle = color; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(-len*Math.cos(ang), -len*Math.sin(ang)); ctx.lineTo(len*Math.cos(ang), len*Math.sin(ang)); ctx.stroke();
      ctx.fillStyle = color; ctx.font = '11.5px system-ui'; ctx.fillText(lbl, len*Math.cos(ang)+6, len*Math.sin(ang)+4); };
    ax(Math.sqrt(l1), eang, css('--loud'), 'Loud');
    ax(Math.sqrt(l2), eang + Math.PI/2, css('--muted'), 'quiet');
    ctx.lineWidth = 1;
    for (let i = 0; i < 22; i++) { const h = 46*Math.exp(-i/5);
      ctx.fillStyle = css('--loud'); ctx.globalAlpha = i < 2 ? .9 : .3;
      ctx.fillRect(120 + i*4.4, 150 - h, 3.2, h); }
    ctx.globalAlpha = 1; ctx.fillStyle = css('--muted'); ctx.font = '10px system-ui';
    ctx.fillText('the 2,048-dim ladder (sketch)', 108, 164);
  }
  if (stage >= 2 && stage < 4) {
    ctx.strokeStyle = css('--ink'); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(-190*Math.cos(theta), -190*Math.sin(theta));
    ctx.lineTo(190*Math.cos(theta), 190*Math.sin(theta)); ctx.stroke(); ctx.lineWidth = 1;
    ctx.strokeStyle = css('--grid');
    for (let i = 0; i < shown; i++) { const p = pts[i], k = p[0]*Math.cos(theta) + p[1]*Math.sin(theta);
      const fx = k*Math.cos(theta), fy = k*Math.sin(theta);
      ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(fx, fy); ctx.stroke();
      ctx.fillStyle = css('--loud'); ctx.beginPath(); ctx.arc(fx, fy, 2.6, 0, 7); ctx.fill(); }
    const sd = Math.sqrt(E(theta));
    ctx.strokeStyle = css('--stiff'); ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(-sd*Math.cos(theta), -sd*Math.sin(theta)); ctx.lineTo(sd*Math.cos(theta), sd*Math.sin(theta)); ctx.stroke();
    ctx.lineWidth = 1;
  }
  ctx.restore();
  document.getElementById('c1_m').style.width = Math.min(100, 100*E(theta)/l1).toFixed(0) + '%';
  document.getElementById('c1_cap').textContent = CAP[stage];
}
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
let timer = null;
function stop() { if (timer) clearInterval(timer); timer = null; }
function setStage(s, animate) {
  stop(); stage = s; trail = (s >= 3) ? trail : [];
  if (s === 1) { shown = (animate && !reduce) ? 0 : n;
    if (animate && !reduce) timer = setInterval(() => { shown = Math.min(n, shown + 2); draw();
      if (shown >= n) stop(); }, 40); }
  else shown = n;
  if (s === 3 && animate && !reduce) { trail = []; let t0 = 0;
    timer = setInterval(() => { t0 += 0.05; theta = t0; trail.push([theta, Math.sqrt(E(theta))]); draw();
      if (t0 >= Math.PI) { stop(); } }, 30); }
  if (s === 3 && (reduce || !animate)) { trail = [];
    for (let t0 = 0; t0 <= Math.PI; t0 += 0.05) trail.push([t0, Math.sqrt(E(t0))]); }
  draw();
}
document.querySelectorAll('[data-st]').forEach(b => b.onclick = () => setStage(+b.dataset.st, true));
document.getElementById('c1_all').onclick = () => {
  if (reduce) { setStage(4, false); return; }
  setStage(1, true);
  setTimeout(() => setStage(2, true), 1900);
  setTimeout(() => setStage(3, true), 4200);
  setTimeout(() => setStage(4, true), 7000);
};
let drag = false;
cv.addEventListener('pointerdown', e => { drag = true; if (stage < 2) stage = 2;
  const r = cv.getBoundingClientRect(); theta = Math.atan2(e.clientY-r.top-CY, e.clientX-r.left-CX); draw(); });
addEventListener('pointermove', e => { if (!drag) return;
  const r = cv.getBoundingClientRect(); theta = Math.atan2(e.clientY-r.top-CY, e.clientX-r.left-CX); draw(); });
addEventListener('pointerup', () => drag = false);
setStage(reduce ? 4 : 2, false);
})();
</script>'''
import re as _re2
HTML = _re2.sub(r'<figure class="fig"><h2>Chapter 1 — "Loud" is variance, and variance is an ellipse</h2>.*?</figure>', lambda m: CH1, HTML, count=1, flags=_re2.S)
assert 'id="c1"' in HTML, 'ch1 scene insertion failed'
open('geometry.html','w').write(HTML)
print('ch1 scene in — bytes:', len(HTML))

# ---------- visualization pass 3 ----------
# 1) CARRY split-experiment visual + 24/24 tally
tally = ''.join('<circle cx="%d" cy="%d" r="6" style="fill:var(--stiff)"/>' % (14 + (i%12)*24, 14 + (i//12)*24) for i in range(24))
CARRYVIZ = '''<div class="toyrow" style="margin:10px 0 4px">
<svg viewBox="0 0 300 150" style="max-width:300px;width:100%" role="img">
<line x1="30" y1="120" x2="200" y2="40" style="stroke:var(--ink);stroke-width:3"/>
<text x="90" y="60" style="font-size:11px;fill:var(--ink)">the Write</text>
<line x1="30" y1="120" x2="180" y2="105" style="stroke:var(--axis);stroke-width:6;opacity:.8"/>
<text x="112" y="132" style="font-size:10.5px;fill:var(--muted)">non-Stiff slice — most of the size</text>
<line x1="30" y1="120" x2="52" y2="42" style="stroke:var(--stiff);stroke-width:6"/>
<text x="10" y="30" style="font-size:10.5px;fill:var(--stiff)">Stiff slice — small</text>
<text x="216" y="80" style="font-size:11px;fill:var(--ink2)">install each</text>
<text x="216" y="94" style="font-size:11px;fill:var(--ink2)">slice alone →</text>
</svg>
<div class="toyui">
<div class="mlabel">Which slice brings the ability back? Stiff wins, fine-tune by fine-tune:</div>
<svg viewBox="0 0 300 52" style="max-width:300px" role="img" data-tip="24 of 24 fine-tunes: the Stiff slice recovers more of the trained ability than a size-matched random slice; the non-Stiff slice fails its matched band 24/24. Source: carry.">{TALLY}</svg>
<div class="mlabel">24 / 24 fine-tunes — and the Stiff slice&#39;s share of the Write&#39;s size:</div>
<div class="htrack" style="max-width:300px" data-tip="stiff_energy_fraction median 0.352 vs 679/2048 = 0.332 expected by chance — the winning slice is not even unusually big."><div class="chline" style="left:33.2%"></div><div class="hfill" style="width:35.2%;background:var(--stiff)"></div><span class="hval" style="left:calc(35.2% + 8px)">35.2% (chance: 33.2%)</span></div>
</div></div>'''.replace('{TALLY}', tally)
_anchor = 'Function rides the Stiff directions; bulk doesn' + chr(39) + 't.</p>'
HTML = HTML.replace(_anchor, _anchor + CARRYVIZ)

# 2) committee widget in the Quorum definition box
COMMITTEE = '''<div class="toyrow" style="margin-top:12px">
<div class="toyui" style="max-width:420px">
<div class="mlabel">The metaphor, live: drag members out of the room<span class="schem">schematic</span></div>
<input type="range" id="cm_s" min="0" max="14" value="0" style="width:100%">
<div id="cm_dots" style="display:flex;gap:6px;flex-wrap:wrap"></div>
<div class="mlabel" id="cm_read"></div>
</div></div>
<script>
(() => {
const box = document.getElementById('cm_dots'); if (!box) return;
for (let i = 0; i < 14; i++) { const d = document.createElement('span');
  d.style.cssText = 'width:16px;height:16px;border-radius:50%;background:var(--loud);display:inline-block;transition:opacity .2s';
  box.appendChild(d); }
const Q = 9;
function upd() {
  const k = +document.getElementById('cm_s').value;
  [...box.children].forEach((d,i) => d.style.opacity = i < k ? .15 : 1);
  const alive = k < Q;
  document.getElementById('cm_read').innerHTML = alive
    ? 'members removed: ' + k + ' — the committee still functions'
    : '<b style="color:var(--stiff)">members removed: ' + k + ' — quorum broken at ' + Q + '; the committee cannot act.</b> For an ability, that break-count is its Quorum.';
}
document.getElementById('cm_s').addEventListener('input', upd); upd();
})();
</script>'''
HTML = HTML.replace('a high one means it is woven through the fabric.</p>',
                    'a high one means it is woven through the fabric.</p>' + COMMITTEE)

# 3) reachability widget (FULCRUM Leg A confound)
REACH = '''<figure class="fig"><h2>Why test-time removal was structurally limited: a rank-r edit cannot reach most of the space</h2>
<p class="how">The other way to pull the lever — edit the trained model directly, no retraining — ran into arithmetic, not biology. An edit of rank r can only touch an r-dimensional slice of the 2,048-dimensional space; everything perpendicular to it is untouchable, guaranteed: at least 1 − r/2048 of any capability&#39;s content is out of reach. Drag r and watch how little even a generous edit can address.</p>
<div class="toyui" style="max-width:560px">
<input type="range" id="rc_s" min="0" max="6" value="2" style="width:100%">
<div><div class="mlabel" id="rc_read"></div>
<div class="htrack" style="height:26px"><div class="hfill" id="rc_fill" style="height:20px;background:var(--loud)"></div><div class="hband" id="rc_lock" style="right:0"></div></div>
<div class="mlabel">blue = reachable by the edit · gray = guaranteed untouchable</div></div>
</div>
<p class="prov">The bound is algebra (1 − r/d), not measurement. It is why FULCRUM&#39;s test-time leg came back INSUFFICIENT rather than refuted: at the layer-strip it could afford, ~81% of every capability&#39;s content was simply unreachable (measured cap 0.811), so "the lever did not move" and "the lever cannot be gripped this way" cannot be told apart. Source: <code>2026-07-18_fulcrum_result.md</code> Leg A.</p></figure>
<script>
(() => {
const s = document.getElementById('rc_s'); if (!s) return;
const RANKS = [1, 8, 64, 256, 679, 1024, 2048];
function upd() {
  const r = RANKS[s.value], f = r/2048;
  document.getElementById('rc_fill').style.width = (f*100).toFixed(1) + '%';
  document.getElementById('rc_lock').style.left = (f*100).toFixed(1) + '%';
  document.getElementById('rc_read').textContent = 'edit rank r = ' + r + '  →  reachable: ' + (f*100).toFixed(1) + '% · untouchable: ' + ((1-f)*100).toFixed(1) + '%';
}
s.addEventListener('input', upd); upd();
})();
</script>'''
HTML = HTML.replace('reach most of a 2048-dim space).</p></figure>',
                    'reach most of a 2048-dim space).</p></figure>' + REACH)

# 4) CLEAVE spokes graphic
import math as _m
def wheel(cx, shared, color2):
    out = ''
    for i in range(20):
        a = i*_m.pi/10
        c = 'var(--neut)' if i < shared else color2
        wdt = 3 if i < shared else 1.6
        out += '<line x1="%d" y1="70" x2="%.1f" y2="%.1f" style="stroke:%s;stroke-width:%s"/>' % (cx, cx+52*_m.cos(a), 70+52*_m.sin(a), c, wdt)
    return out
SPOKES = ('<div style="margin:10px 0 4px"><svg viewBox="0 0 320 150" style="max-width:320px;width:100%" role="img" '
  'data-tip="Two independent measurements of the same top-20 Stiff directions. Green spokes: directions both runs agree on (18.6% of 20 is about 4). Every other spoke appears in only one run.">'
  + wheel(80, 4, 'var(--loud)') + wheel(240, 4, 'var(--stiff)')
  + '<text x="44" y="140" style="font-size:10.5px;fill:var(--muted)">measurement run A</text>'
  + '<text x="204" y="140" style="font-size:10.5px;fill:var(--muted)">measurement run B</text>'
  + '<text x="118" y="14" style="font-size:11px;fill:var(--neut)">shared: ~4 of 20</text>'
  + '</svg><span class="schem">schematic of the 18.6%</span></div>')
HTML = HTML.replace('had to be re-scoped — and was.</p>',
                    'had to be re-scoped — and was.</p>' + SPOKES)

for probe in ['id="cm_dots"', 'id="rc_s"', 'measurement run A', '24 / 24 fine-tunes']:
    assert probe in HTML, 'missing: ' + probe
open('geometry.html','w').write(HTML)
print('viz pass 3 in — bytes:', len(HTML))

# ---------- hero opening ----------
HERO = '''<header>
<p class="eyebrow">The geometry program · eight pre-registered studies · 24 PaliGemma fine-tunes · July 2026</p>
<h1 style="font-size:31px">A learned ability can hang by a single thread — or by a thousand. We cut them out, one direction at a time, and found out which.</h1>
<div class="tiles" style="margin-top:16px">
<div class="tile"><div class="n" style="font-size:30px">1 → 1,028</div><div class="l">directions an ability needs before it breaks — a 1,000× range inside one model, with no "storage constant" in sight</div></div>
<div class="tile"><div class="n" style="font-size:30px">ρ = 0.65</div><div class="l">the one signal that predicts removability in advance — pre-registered, survives multiple-comparison correction; size and loudness predict nothing</div></div>
<div class="tile"><div class="n" style="font-size:30px">18.6%</div><div class="l">how often the field&#39;s "top-20 most important directions" agree with themselves when measured twice</div></div>
<div class="tile"><div class="n" style="font-size:30px">24 / 24</div><div class="l">fine-tunes where the small, quiet slice of the update carries the ability — and the big loud slice doesn&#39;t</div></div>
</div>
<p class="sub" style="margin-top:16px;max-width:80ch"><b>Here we show:</b>&ensp;
<b>(1)</b> Fine-tuning writes into the directions where the model is most <em>sensitive</em> — while its learning signal concentrates somewhere else entirely (26× vs 1.2× over chance).&ensp;
<b>(2)</b> Every installed ability has a <em>Quorum</em> — the number of directions it needs to survive — and Quorums span three orders of magnitude in the same network.&ensp;
<b>(3)</b> The Quorum is predictable <em>before you cut</em>: an ability&#39;s footprint in the sensitive subspace forecasts it; how big the update is forecasts nothing.&ensp;
<b>(4)</b> And the trap we did not fall into: that predictor is <em>not a control knob</em> — penalizing its subspace collapses the Quorum, but so does penalizing a random one. The control most studies never run is the one that mattered.</p>
<p class="sub" style="margin-top:12px;max-width:80ch">Every sentence above is a sealed, pre-registered measurement — sources and confidence intervals are on the figures below. The rest of this page earns those sentences: five steps of intuition, then the evidence, then the kill.</p>
</header>'''
import re as _re3
HTML = _re3.sub(r'<header>.*?</header>', lambda m: HERO, HTML, count=1, flags=_re3.S)
assert '1,028' in HTML and 'Here we show' in HTML
open('geometry.html','w').write(HTML)
print('hero in — bytes:', len(HTML))
