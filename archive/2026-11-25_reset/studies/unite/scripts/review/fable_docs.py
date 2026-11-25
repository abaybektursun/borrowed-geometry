# Do a new job J and its reference older job O* draw on the same documents? Not excluded by the items builder.
import json, pathlib, numpy as np, re, sys
HV = pathlib.Path('/Users/abaybektursun/projects/interp_research-neurons-harvest'); EX = pathlib.Path('/Users/abaybektursun/projects/interp_research-neurons-explain')
src = open('/Users/abaybektursun/projects/interp_research-unite/studies/unite/scripts/build_items.py').read()
sdir = re.search(r'^S_DIR = (.*)$', src, re.M).group(1); print('S_DIR expr:', sdir)
S_DIR = eval(sdir, {'HV': HV, 'EX': EX, 'HOME': pathlib.Path('/Users/abaybektursun/projects'), 'pathlib': pathlib})
CORPUS = HV/'bank/neurons/w1/q4b/1/out/corpus/corpus/tok/olmo3'
offsets = np.load(CORPUS/'doc_offsets.npy')
s_tok = np.load(S_DIR/'positions.npz')['tok']; s_poles = json.load(open(S_DIR/'positions_poles.json'))
pt = {p: s_tok[i] for i, p in enumerate(s_poles)}
items = json.load(open(sys.argv[1]))
vg = {r['job']: r for r in json.load(open('/Users/abaybektursun/projects/interp_research-unite/studies/unite/results/j4/verdict_gradient.json'))['job_rows']}
vd = {r['job']: r for r in json.load(open('/Users/abaybektursun/projects/interp_research-unite/studies/unite/results/j4/verdict_direct.json'))['job_rows']}
rows = []
for j in items['jobs']:
    if not j['primary']: continue
    o = next(o for o in j['older'] if o['c'] == j['o_star'])
    dj = np.searchsorted(offsets, pt[j['pole']][j['ranks']], 'right'); do = np.searchsorted(offsets, pt[j['pole']][o['ranks']], 'right')
    shared = set(dj.tolist()) & set(do.tolist())
    rows.append(dict(job=j['job'], n=j['pole'][:-1], share_J_in_shared_doc=float(np.isin(dj, list(shared)).mean()) if shared else 0.0, any=bool(shared), nJdocs=len(set(dj.tolist())), nJ=len(dj), Tg=vg[j['job']]['T'], cg=vg[j['job']]['cancelled'], Td=vd[j['job']]['T'], cd=vd[j['job']]['cancelled']))
print('primary jobs', len(rows), 'J and O* share at least one document:', sum(r['any'] for r in rows), ' mean share of J contexts in a document also in O*: %.3f' % np.mean([r['share_J_in_shared_doc'] for r in rows]))
print('jobs whose J contexts come from one document only:', sum(r['nJdocs'] == 1 for r in rows), ' median distinct documents per J:', np.median([r['nJdocs'] for r in rows]), ' median nJ', np.median([r['nJ'] for r in rows]))
for name, T, c in (('gradient', 'Tg', 'cg'), ('direct', 'Td', 'cd')):
    live = [r for r in rows if not r[c]]
    a = [r[T] for r in live if r['any']]; b = [r[T] for r in live if not r['any']]
    print(name, 'live', len(live), 'shares a doc: n', len(a), 'median T %.3f' % np.median(a), ' no shared doc: n', len(b), 'median T %.3f' % np.median(b))
    # bootstrap over neurons of the no-shared-doc median
    by = {}
    for r in live:
        if not r['any']: by.setdefault(r['n'], []).append(r[T])
    k = sorted(by); rng = np.random.default_rng(3); m = [np.median([x for i in rng.integers(0, len(k), len(k)) for x in by[k[i]]]) for _ in range(4000)]
    print(name, 'no-shared-doc median T interval', np.round(np.percentile(m, [2.5, 97.5]), 3))
