"""The geometry dashboard — clean single-pass generator.
Prose: authored here, one voice. Machinery: proven widgets/charts from gen_blocks.py.
Every number traces to a sealed result doc; provenance lines name the pointers.
Build: python3 gen.py  ->  geometry.html
"""
import gen_blocks as B
import re as _re
SCENE_LOUD = _re.sub(r'(?s)</div></div>\s*<p class="how"[^>]*>.*?</figure>', '</div></div>', B.SCENE_LOUD)
assert '</figure>' not in SCENE_LOUD

def fig(title, how, body, prov, accent=None):
    style = ' style="border-left:4px solid var(--%s)"' % accent if accent else ''
    hows = ''.join('<p class="how">%s</p>' % h for h in (how if isinstance(how, list) else [how]))
    return ('<figure class="fig"%s><h2>%s</h2>%s\n%s\n<p class="prov">%s</p></figure>\n'
            % (style, title, hows, body, prov))

def part(n, title, intro):
    dots = '<span class="pdots">' + ''.join('<i class="on"></i>' if i < n else '<i></i>' for i in range(5)) + '</span>'
    return ('<div class="act">' + dots + 'Part %d of 5 — %s</div>\n<p class="sub" style="font-size:13px">%s</p>\n'
            % (n, title, intro))

HERO = B.HERO.replace(
    'The rest of this page earns those sentences: five steps of intuition, then the evidence, then the kill.',
    'The rest of this page earns those sentences, in five parts: <b>the objects → the paradox → the Quorum → the causal test → the audit</b>. Nothing below is decoration; every chart carries its number, its confidence interval, and its source.')
HERO = HERO.replace(
    'The rest of this page earns those sentences, in five parts: <b>the objects → where training writes → the Quorum → the causal test → the audit</b>.',
    'The rest of this page earns those sentences, in five parts: <b>the objects → the paradox → the Quorum → the causal test → the audit</b>.')


# ---------- visual polish layer ----------
def _p(blk, *pairs):
    for a, b in pairs:
        assert a in blk, 'polish anchor missing: ' + a[:60]
        blk = blk.replace(a, b)
    return blk

HELPER = """<script>
window.__crisp = cv => {
  const d = Math.min(window.devicePixelRatio || 1, 3), w = cv.width, h = cv.height;
  cv.style.width = w + 'px'; cv.style.maxWidth = '100%'; cv.style.height = 'auto';
  cv.width = w * d; cv.height = h * d;
  const x = cv.getContext('2d'); x.scale(d, d); return x;
};
</script>"""

EXTRA_CSS = (".fig{transition:box-shadow .25s}"
  ".fig:hover{box-shadow:0 6px 24px rgba(0,0,0,.14)}"
  "canvas{border-radius:8px}"
  ".pdots{display:inline-flex;gap:4px;margin-right:10px;vertical-align:1px}"
  ".pdots i{width:7px;height:7px;border-radius:50%;background:var(--grid);display:inline-block}"
  ".pdots i.on{background:var(--loud)}")

SCENE_LOUD = _p(SCENE_LOUD,
  ("cv.getContext('2d')", "__crisp(cv)"),
  ("if (stage >= 3 && trail.length) { ctx.strokeStyle = css('--loud'); ctx.globalAlpha = .45;",
   "if (stage >= 3 && trail.length) { ctx.strokeStyle = css('--loud'); ctx.globalAlpha = .45; ctx.shadowColor = css('--loud'); ctx.shadowBlur = 10;"),
  ("ctx.stroke(); ctx.globalAlpha = 1; }",
   "ctx.stroke(); ctx.globalAlpha = 1; ctx.shadowBlur = 0; }"),
  ("if (stage >= 4) {\n    ctx.strokeStyle = css('--loud'); ctx.lineWidth = 2.5;",
   "if (stage >= 4) {\n    ctx.shadowColor = css('--loud'); ctx.shadowBlur = 9;\n    ctx.strokeStyle = css('--loud'); ctx.lineWidth = 2.5;"),
  ("for (let i = 0; i < 22; i++) { const h = 46*Math.exp(-i/5);",
   "ctx.shadowBlur = 0;\n    for (let i = 0; i < 22; i++) { const h = 46*Math.exp(-i/5);"),
  ("setStage(reduce ? 4 : 2, false);",
   "if (!reduce && 'IntersectionObserver' in window) { const io = new IntersectionObserver(es => { if (es[0].isIntersecting) { io.disconnect(); document.getElementById('c1_all').click(); } }, {threshold: .5}); io.observe(cv); }\nsetStage(reduce ? 4 : 2, false);"))

MTH2 = _p(B.SCRIPT_MTH,
  ("cv.getContext('2d')", "__crisp(cv)"),
  ("function polar(f, color) { ctx.strokeStyle = color; ctx.globalAlpha = .6;",
   "function polar(f, color) { ctx.strokeStyle = color; ctx.globalAlpha = .6; ctx.shadowColor = color; ctx.shadowBlur = 8;"),
  ("ctx.stroke(); ctx.globalAlpha = 1; }",
   "ctx.stroke(); ctx.globalAlpha = 1; ctx.shadowBlur = 0; }"))

ANGLE2 = _p(B.ANGLE, ("cv.getContext('2d')", "__crisp(cv)"))
MORPH2 = _p(B.MORPH,
  ("cv.getContext('2d')", "__crisp(cv)"),
  ("ctx.strokeStyle = css('--stiff'); ctx.lineWidth = 2;",
   "ctx.shadowColor = css('--stiff'); ctx.shadowBlur = 8; ctx.strokeStyle = css('--stiff'); ctx.lineWidth = 2;"))
TOY2 = _p(B.SCRIPT_TOY,
  ("cv.getContext('2d')", "__crisp(cv)"),
  ("ctx.strokeStyle = css('--ink'); ctx.lineWidth = 3;",
   "ctx.shadowColor = css('--ink'); ctx.shadowBlur = 6; ctx.strokeStyle = css('--ink'); ctx.lineWidth = 3;"))

CROWN2 = B.FIG_CROWN.replace('style="fill:var(--stiff);fill-opacity:.85"',
                             'style="fill:var(--stiff);fill-opacity:.9;stroke:var(--surface);stroke-width:2"')
SPEC2 = (B.FIG_SPECTRUM
  .replace('r="5.5" style="fill:var(--loud)"', 'r="6" style="fill:var(--loud);stroke:var(--surface);stroke-width:2"')
  .replace('r="4.5" style="fill:var(--axis)"', 'r="5" style="fill:var(--axis);stroke:var(--surface);stroke-width:2"'))
FULC2 = B.FIG_FULCRUM.replace('r="5.5" style="fill:var(--stiff)" data-tip',
                              'r="5.5" style="fill:var(--stiff);stroke:var(--surface);stroke-width:2" data-tip'
  ).replace('r="5.5" style="fill:var(--axis)" data-tip',
            'r="5.5" style="fill:var(--axis);stroke:var(--surface);stroke-width:2" data-tip')

PAGE = []
PAGE.append('<title>The Geometry of Fine-Tuning — where training writes vs. where abilities live</title>\n')
PAGE.append(B.CSS.replace('</style>', EXTRA_CSS + '</style>') + '\n' + HELPER + '\n<div class="wrap">\n')
PAGE.append(HERO)

# ---------------- PART 1 ----------------
PAGE.append(part(1, 'The objects: the Write, Loud, and Stiff',
  'Everything on this page happens in one space: a layer of the network has ~2,048 directions its state can vary in, '
  'and fine-tuning leaves a footprint there — <b>the Write</b>, the difference between the tuned weights and the originals. '
  'This part earns the other two names, each with an experiment you can run yourself. '
  'The fourth object, the <b>Quorum</b>, gets Part 3 to itself.'))


SLIDERS = ''.join('<line x1="%d" y1="20" x2="%d" y2="120" style="stroke:var(--grid)"/><circle cx="%d" cy="%d" r="5" style="fill:var(--muted)"/>' % (22+i*22, 22+i*22, 22+i*22, 45+((i*37)%60)) for i in range(12))
ARROWS = ''.join('<line x1="%d" y1="%d" x2="%d" y2="%d" style="stroke:var(--loud);stroke-width:2.5"/>' % (22+i*22, 45+((i*37)%60), 22+i*22, 45+((i*37)%60)+d) for i,d in [(1,-18),(3,10),(6,-26),(8,6),(10,-12)])
STEP0_SVG = '<svg viewBox="0 0 300 140" style="max-width:300px;width:100%" role="img" data-tip="A state = one setting of all 2,048 sliders. A direction = a fixed pattern of moves across many sliders at once (blue). The Write is one particular such pattern — the one training chose.">' + SLIDERS + ARROWS + '<text x="16" y="136" style="font-size:10px;fill:var(--muted)">2,048 sliders (12 drawn) · blue = one *direction* = one pattern of moves</text></svg>'

PAGE.append(fig('Step zero — what "a direction" even means here',
  ['A layer&#39;s state is just a list of 2,048 numbers. Picture a mixing desk with 2,048 sliders: one input to the model = one setting of all the sliders. That is the honest, unglamorous truth under every picture on this page.',
   'A <b>direction</b> is a fixed pattern of moves across many sliders at once — "+0.3 of slider 7, −0.1 of slider 1,912, a pinch of the rest." Moving along the direction means pushing that whole pattern harder. A single slider on its own is just the simplest possible direction; the patterns that matter here involve thousands.',
   'That is all the geometry you need to own: <b>a state is a point, a direction is a pattern of change, and the Write is one particular pattern — the one training chose.</b> Our pictures draw 2 dimensions instead of 2,048; the calibration box below is where we pay for that shortcut honestly.'],
  STEP0_SVG,
  'No data in this figure — it is the vocabulary the rest of the page is written in.'))

PAGE.append(fig('Loud — watch variance become an ellipse',
  ['Feed the model inputs and one layer&#39;s activations form a cloud of points. "Loud" is nothing more than '
   'the geometry of that cloud. Press <b>Play</b>, or step through the stages; drag on the canvas anytime to steer the direction yourself.'],
  SCENE_LOUD,
  'The stage-4 ellipse is computed from the exact sample covariance of these dots — not decorative. Formally: '
  'Loud directions = top eigenvectors of Σ = E[x·xᵀ]; "energy" along a direction = mean squared projection; '
  '"energy share" = Pythagoras (squared lengths split across perpendicular axes). Instruments: house residual-stream statistics; see the appendix glossary.'))

PAGE.append(fig('Stiff — the same rotation, a different question',
  ['Now forget the cloud and <b>push</b>: nudge the layer&#39;s state along a direction by a tiny amount and measure how much '
   'the model&#39;s <em>output</em> changes, through the entire rest of the network. That response traces a second ellipse. '
   'Same geometry, different experiment — <b>Loud asks what the data does here; Stiff asks what a push would break downstream.</b> '
   'A drum: Loud is where the head vibrates when the band plays; Stiff is where it resists your finger. '
   'Switch modes below and note the two long axes disagree — Part 2 measures how much that disagreement matters.',
   '<i>You might be thinking: surely sensitive and loud are the same thing — whatever carries the most signal should matter most downstream. In a one-layer network you would be provably right. Keep that instinct; Part 2 shows exactly where it breaks, and the last figure of Part 2 shows why.</i>'],
  B.STIFF_MARKUP,
  'Schematic (2 of ~2,048 dimensions). The real Stiff operator: the Gauss–Newton/Fisher curvature form, measured by pushing '
  'perturbations through the full model — <code>2026-07-12_specter_result.md</code> (gated spectral completion, fp32-certified).'))

PAGE.append(fig('Calibration — in 2,048 dimensions, chance itself is nearly perpendicular',
  ['One warning before any finding: in three dimensions two random arrows sit at a noticeable angle, but in 2,048 dimensions '
   '<b>almost any two unrelated directions are already nearly perpendicular by chance</b>. The demo below samples fresh random '
   'pairs live — drag the dimension up and watch the angles crush into a spike at 90°.',
   '<i>You might be thinking: then what could even count as a finding up here?</i> Exactly the right question. '
   '"Loud and Stiff are perpendicular" is not by itself a finding — chance predicts it. Every measurement on this page is '
   'therefore stated <b>against a random baseline</b> (the gray bands in every chart). The findings are the deviations: '
   'where the Write leans, where the learning signal leans, and what those deviations cost. Whenever a figure surprises you, '
   'check its gray band first — that is what "nothing going on" looks like.'],
  ANGLE2,
  'The demo is mathematics demonstrating itself (live sampling, no model data). The measured deviations from chance follow in Part 2.',
  accent='stiff'))

# ---------------- PART 2 ----------------
PAGE.append(part(2, 'The paradox: four sealed measurements that refuse to fit together',
  'Guess first, then read the four measurements in order — each one is simple, and they cannot all be comfortable at once. '
  'The toy lets you hold the tension in your hands; the last figure resolves it.'))

PAGE.append(B.QUIZ1.replace('That tension is Act I.', 'That tension is this whole part.') + '\n')

PAGE.append(fig('Measurement 1 — the Write lands deep in Stiff territory',
  'Score each fine-tune&#39;s Write by how Stiff its directions are, on a 0–1 scale where random directions land in the gray band '
  'around 0.5. The Writes score 0.75–0.80. Whatever fine-tuning does, it accumulates its changes where the model is most sensitive.',
  B.FIG_WRITES,
  'Source: <code>2026-07-12_specter_result.md</code> R11 — stiffness quantiles 0.802 / 0.750 vs matched-random band [0.459, 0.541], '
  'p = 0.001 each, across the 24 fine-tunes. The never-written directions sit at 0.601 — barely off chance.'))

PAGE.append(fig('Measurement 2 — but the learning signal lives in Loud, not Stiff',
  'Where does the training gradient — the signal that drives learning — concentrate? Twenty Loud directions capture 26× more of it '
  'than twenty random ones. Twenty Stiff directions capture nothing above chance (1.16×). Hold this against Measurement 1: '
  '<b>the search runs in Loud, yet the Write accumulates in Stiff.</b> That is the paradox.',
  B.FIG_SIGNAL,
  'Source: <code>2026-07-17_cleave_result.md</code> R4 at rank 20 (0.256 = 26.2× vs random 0.0098; Stiff 0.0113 = 1.16×). '
  'Loud ⊥ Stiff established in <code>2026-07-14_ration_result.md</code> R3.'))

PAGE.append(fig('Measurement 3 — forcing learning into Stiff makes it worse',
  'Maybe Stiff is simply where abilities <em>should</em> be built? Test it: constrain a new ability to be learned inside each '
  'direction-set, same budget. Building inside Stiff comes out <b>worst — below random</b>. Stiffness marks where the model can be '
  'hurt, not where it can grow.',
  B.FIG_STENCIL,
  'Source: <code>2026-07-16_stencil_result.md</code> — gains random 0.031 ≥ Loud 0.028 &gt; Stiff 0.022, scale-matched arms; '
  'Loud is the most reliable by competence-bar reach (6/9 vs 2/9).'))

PAGE.append(fig('Measurement 4 — yet the Stiff slice of the Write is what carries the ability',
  'Split each fine-tune&#39;s Write into its Stiff part and everything else, and re-install each slice alone. The small Stiff slice '
  'brings the trained ability back — for <b>24 of 24 fine-tunes</b> — while holding a chance-level share of the Write&#39;s size '
  '(35.2% vs 33.2% expected). The big slice, holding most of the size, fails its matched control 24/24. Size lies; direction decides.',
  B.FIG_CARRY,
  'Source: <code>2026-07-12_carry_result.md</code> — stiff slice beats its 679-dim matched-random band 12/12 discovery + 12/12 sealed; '
  'energy share 0.339–0.381 (median 0.352) vs 0.332 chance.'))

PAGE.append(fig('Hold the paradox in your hands' + '<span class="schem">schematic — 2 of 2,048 dims, mechanics not data</span>',
  'The cartoon version of Measurements 1–4: one Loud direction, one Stiff direction, the Write as a draggable arrow with a big Loud '
  'component and a small Stiff one. Do the two surgeries. <b>Delete the big Loud component: the size meter crashes, the ability '
  'doesn&#39;t care. Delete the small Stiff component: the size barely moves, the ability dies.</b> Every norm-based intuition about '
  '"how much a fine-tune changed" fails for exactly this reason.',
  B.TOY_MARKUP,
  'The high-dimensional versions of these two clicks are Measurement 4 (carry) and Part 3&#39;s removal experiments (quorum).'))

PAGE.append(fig('The resolution: depth is what separates Loud from Stiff',
  ['<i>Fair warning: this is the subtlest idea on the page — worth reading twice, and the slider teaches it better than the words.</i>',
   'The paradox dissolves once you ask what the two ellipses answer. For a <b>single linear layer</b> the math forces them together — '
   'sensitivity to a nudge is proportional to input variance, so in a shallow world <b>Stiff and Loud are the same ellipse</b>. '
   'Depth is the wedge: Stiffness is Loudness <em>as reweighted by everything downstream</em>. Drag the slider and watch the '
   'shallow-world identity break.',
   'Read the measured anti-alignment through that lens and it stops being a curiosity: the network&#39;s later layers systematically '
   '<b>mute the locally-loudest signals and amplify quiet ones</b>. Training&#39;s search follows the local signal (Loud); what ends up '
   'mattering to the output — and what the Write settles into — is what survives the downstream reweighting (Stiff). This paragraph is '
   'the definitional reading of the two operators; the empirical content is Measurements 1–4 above.'],
  MORPH2,
  'The shallow-world identity is a two-line derivation for a linear layer with squared loss; the deep-network separation is the '
  'measured content of Part 2 (specter R11, cleave R4, ration R3).'))

# ---------------- PART 3 ----------------
PAGE.append(part(3, 'The Quorum: counting what an ability actually needs',
  'Part 2 located the Write — but never said how much of it an ability truly depends on. To go further you need a number for '
  '<em>necessity</em>, and to trust that number you need to watch the deletion happen. Guess first; then the definition; then the '
  'measurement that kills a piece of folklore.'))

PAGE.append(B.QUIZ2 + '\n')

PAGE.append(fig('The Quorum, defined — because we coined the word',
  ['In ordinary language a <b>quorum</b> is the minimum number of committee members present for the committee to act — one fewer '
   'and nothing passes. Our measurement: delete an ability&#39;s directions one at a time, <b>re-testing the ability after every '
   'deletion</b>. For a while nothing happens — the remaining directions carry it. Then, at some count, the ability collapses. '
   '<b>That count is the ability&#39;s Quorum.</b> Try both below: drag members out of the committee, and watch the deletion loop run.',
   'Fine print, because it is what makes the number honest: "collapses" means retention drops below 94.6% of the installed level — '
   'a threshold frozen <em>before any data existed</em>. Every ability is measured twice: deleting Loudest-first (the smart order) '
   'and deleting at random (the control).'],
  B.COMMITTEE + '\n' + B.QANIM_INNER,
  'Threshold and removal ladders: <code>2026-07-18_quorum_result.md</code> §2 (ρ_break = 0.946, knee of the pooled random-null curve, '
  'frozen pre-unblinding). The loop is schematic; the measured crossing points are the next figure.',
  accent='loud'))

PAGE.append(fig('The Quorum spectrum: 1 to 1,028 — there is no storage constant',
  ['Thirteen abilities, installed by thirteen fine-tunes, each measured both ways: <span style="color:var(--loud)">●</span> '
   'deleting Loudest-first vs <span style="color:var(--muted)">●</span> deleting at random. The axis is how many of the 2,048 '
   'directions had to go before the ability broke — logarithmic, so every step rightward is 10×.',
   'Top row: diagram Q&amp;A dies after ~1 smart deletion — the ability hangs on a thread. Bottom row: general visual Q&amp;A '
   'survives until 1,028 are gone — over half the space. Two findings at once: <b>smart always beats random</b> (every blue dot '
   'left of its gray partner, ~5.5× fewer deletions at the median), and <b>there is no single answer</b> — the spread is a smooth '
   'continuum across three orders of magnitude. The "storage size of a neural ability" the field implicitly assumes does not exist. '
   'Which forces the next question: can you predict an ability&#39;s Quorum before cutting?'],
  SPEC2,
  'Source: <code>2026-07-18_quorum_result.md</code> R2, sealed n=13 — paired advantage median 173.8 [113.2, 308.2] vs null band 50.4; '
  'unimodality p=0.22. Hover any dot for that ability&#39;s numbers. Recomputed from <code>results/quorum_verdict</code>.'))

PAGE.append(fig('The crown result: the Stiff share predicts the Quorum — size and loudness predict nothing',
  ['Each dot is an ability: x = how much of its Write sits in Stiff directions, y = its Quorum. Rank correlation +0.65 — '
  'pre-registered, and it survives the multiple-comparison gate. The two predictors everyone would try first — the Write&#39;s '
  'size, its Loud concentration — predict nothing (+0.02, +0.22; inset). Note what this is and isn&#39;t: <b>predictive-of, '
  'not a control knob</b>. Part 4 exists to test the difference, and the answer changes the reading.',
  '<i>You might be thinking: a correlation from thirteen points? So were we. That is why the predictor list and the pass/fail '
  'gate were frozen before any data existed, why the two rival predictors fail the identical test, and why Part 4 immediately '
  'tries to break the survivor instead of celebrating it.</i>'],
  CROWN2,
  'Source: <code>2026-07-18_quorum_result.md</code> R4 — Spearman ρ = 0.654, p = 0.015, FDR-pass, n = 13. This page&#39;s dataset '
  'was re-joined from the raw census (<code>quorum_arm0_merged</code>) and reproduces the sealed ρ = 0.6538 digit-for-digit.'))

PAGE.append(fig('The diffuseness is in the code, not the training run',
  'One escape hatch remains: maybe abilities need many directions only because training wandered through many. Close it: take the '
  'Write, mathematically squeeze it to 8 dimensions, re-install, re-measure. <b>An 8-dimensional write still needs ~150 Loud '
  'directions to remove.</b> The mismatch is representational — the Write&#39;s own directions simply are not the Loud directions. '
  'The rank-1 control shows the instrument isn&#39;t blind: a truly one-dimensional write has Quorum exactly 1.',
  B.FIG_SQUEEZE,
  'Source: <code>2026-07-18_quorum_result.md</code> R3 (training-free SVD truncation; full 205 → r64 140 → r8 153 → r1 1.0). '
  'Companion control P3: destroy the Loud <em>ordering</em> and the advantage vanishes (3.8 → 156) — real variance structure, '
  'not a coordinate trick.'))

# ---------------- PART 4 ----------------
PAGE.append(part(4, 'The causal test: a prediction is not a lever',
  'Part 3 earned a predictor. Science that stops there ships a correlation dressed as a mechanism. So: if the Stiff share '
  '<em>causes</em> removability, steering it should steer the Quorum — and the steering must beat a matched control.'))

PAGE.append(fig('The kill: the lever is real — and it is not the Stiff directions',
  ['Add a penalty against writing into Stiff during training. It works spectacularly: Quorum 669 → 5 → 1 (orange). '
   '<b>Then the control: penalize a matched random subspace instead — it works just as well</b> (gray, 669 → 1). Any narrow '
   'penalty concentrates the update. The prediction from Part 3 stands; the causal lever it suggested is generic. This is the '
   'control most steering papers never run, and it is the difference between our claim and folklore.',
   'Two genuine asymmetries survive for the Stiff penalty — it actually lowers the footprint it targets (0.341 → 0.265; the random '
   'penalty leaves it untouched) and it costs 4× less competence (−6% vs −25%). And one flag for the future: <em>rewarding</em> '
   'stiffness makes an ability harder to remove (Quorum 1,601) — a possible protection knob, flagged, not claimed.'],
  FULC2,
  'Source: <code>2026-07-18_fulcrum_result.md</code> Leg B — H_steerable real but GENERIC; curvature-specificity refuted by the '
  'matched random-subspace control at every λ.'))

PAGE.append(fig('Why the direct route was structurally blocked: a rank-r edit cannot reach most of the space',
  'The other way to pull the lever — edit the trained model directly, no retraining — ran into arithmetic. An edit of rank r touches '
  'an r-dimensional slice of the 2,048-dimensional space; at least 1 − r/2048 of any ability&#39;s content is untouchable, guaranteed. '
  'Drag r and watch how little even a generous edit can address. This is why the test-time leg returned INSUFFICIENT rather than '
  'refuted: at the affordable strip, ~81% of every ability&#39;s content was simply out of reach, so "the lever did not move" and '
  '"the lever cannot be gripped this way" cannot be told apart.',
  B.REACH_MARKUP,
  'The bound is algebra (1 − r/d). Measured cap at FULCRUM&#39;s strip: 0.811 — <code>2026-07-18_fulcrum_result.md</code> Leg A, '
  'frozen verdict INSUFFICIENT-primary.'))

# ---------------- PART 5 ----------------
PAGE.append(part(5, 'The audit: why you can believe Parts 1–4',
  'Two of this program&#39;s eight studies exist to attack the other six. What they caught is the reason the confident claims '
  'above deserve confidence.'))

PAGE.append(fig('The reproducibility trap: measure the "important 20 directions" twice, agree 18.6%',
  'The Stiff map is estimated from data — so estimate it three independent times and compare the top directions each run finds. '
  'At rank 20 — exactly the working rank an earlier study in this program froze — the runs agree on <b>18.6%</b> of their '
  'directions. Narrow "most important directions" lists are not stable objects; only the broad subspace (rank ~350+) reproduces. '
  'Every result on this page that touches Stiff uses the broad, certified object — because this figure forced it to.',
  B.FIG_CLEAVE,
  'Source: <code>2026-07-17_cleave_result.md</code> R1 — three independent measurements (disjoint items × seed families); gray = '
  'the agreement random directions would show. What survives re-measurement: the operator&#39;s action and the Loud basis.'))

PAGE.append(fig('The whole arc in one map',
  'Eight studies, read left to right: six of groundwork and nulls, one genuine prediction, one killed lever — with the two caught '
  'errors marked as loudly as the wins, because catching them is what licenses believing the rest.',
  B.ARC,
  'Verdict-level chain; every box&#39;s numbers live in its sealed result doc on branch <code>main</code>. All eight: PaliGemma '
  'fine-tune family, frozen pre-registrations, adversarial critic passes.'))

PAGE.append('<figure class="fig"><h2>Appendix — the formal glossary</h2>'
  '<p class="how">Every plain word on this page pinned to its precise mathematical object, so a technical reader can verify the '
  'popular language never drifted from what was measured.</p>' + B.GLOSSARY + '<p class="prov">Operator identities and gates: <code>specter</code>, <code>quorum</code> §2, house instrument docs.</p></figure>\n')

PAGE.append('<p class="sub" style="font-size:12.5px;color:var(--muted)">Standards: every number recomputed from sealed analysis '
  'artifacts, never quoted from summaries; the crown scatter re-joined from the raw census reproduces the sealed ρ = 0.6538 '
  'digit-for-digit; palettes colorblind-validated in both themes; every chart carries hover detail and its source; schematics are '
  'badged as schematics. Companion page: the lineage dashboard (what survives fine-tuning across the model chain).</p>\n')

PAGE.append('</div>\n<div id="tip" role="tooltip"></div>\n')
PAGE.append(B.SCRIPT_TIP + '\n' + MTH2 + '\n' + TOY2 + '\n' + B.SCRIPT_RC + '\n' + B.SCRIPT_QUIZ + '\n')

html = ''.join(PAGE)
assert html.count('<div class="act">') == 5
assert html.count('<figure class="fig"') == 19, html.count('<figure class="fig"')
for wid in ['id="c1"', 'id="mth"', 'id="hd"', 'id="toy"', 'id="mo"', 'id="cm_dots"', 'id="qbars"', 'id="rc_s"', 'id="q1"', 'id="q2"']:
    assert wid in html, wid
assert 'Chapter' not in html and 'Act I' not in html
for _name in ['SCENE_LOUD','STIFF_MARKUP','ANGLE','TOY_MARKUP','MORPH','COMMITTEE','REACH_MARKUP','QANIM_INNER',
              'FIG_WRITES','FIG_SIGNAL','FIG_STENCIL','FIG_CARRY','FIG_SPECTRUM','FIG_CROWN','FIG_SQUEEZE',
              'FIG_FULCRUM','FIG_CLEAVE','ARC']:
    _blk = SCENE_LOUD if _name == 'SCENE_LOUD' else getattr(B, _name)
    assert '</figure>' not in _blk, _name + ' contains a stray figure-closer'
open('geometry.html', 'w').write(html)
print('CLEAN REWRITE — bytes:', len(html), '· figures:', html.count('<figure class="fig"'))
