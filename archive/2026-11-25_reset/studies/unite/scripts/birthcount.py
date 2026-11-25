import json,os,re,numpy as np,collections as C
home=os.path.expanduser('~/projects/')
ex=home+'interp_research-neurons-explain/bank/w4/o7_s_v2/explain/'
tokdir=home+'interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus/tok/olmo3/'
toks=np.load(tokdir+'tokens.npy',mmap_mode='r')
tok=np.load(ex+'positions.npz')['tok']; pp=json.load(open(ex+'positions_poles.json')); pole_ids=pp if isinstance(pp,list) else pp['poles']; idx={p:i for i,p in enumerate(pole_ids)}
rows=[json.loads(l) for l in open(home+'interp_research-neurons-explain/bank/w5/verdict/samples/q2_clusters.jsonl')]
by=C.defaultdict(list)
for r in rows: by[r['pole']].append(r)
def toksof(r): return set(np.asarray(toks[tok[idx[r['pole']],r['ranks']]]).tolist())
res=[];ctx_at=C.Counter()
for r in rows:
    if r['status']!='late_primary' or len(r['ranks'])<3: continue
    tb=r['t_before']; birth=r['birth_pct']
    older=[o for o in by[r['pole']] if o is not r and not o['echo'] and o['present_pct'][tb] and len(o['ranks'])>=3]
    if not older: res.append((r,0,False,birth)); continue
    T=toksof(r); clean=[o for o in older if not (toksof(o)&T)]
    res.append((r,len(clean),len(clean)>0,birth))
    if clean:
        ctx_at[birth]+=len(r['ranks'])+sum(len(o['ranks']) for o in clean)
print('late jobs with >=3 contexts:',len(res),'flagged',sum(bool(x[0]['flagged']) for x in res))
ok=[x for x in res if x[2]]
print('have an older job present at t_before, >=3 contexts, no shared token:',len(ok),'flagged',sum(bool(x[0]['flagged']) for x in ok),'poles',len({x[0]['pole'] for x in ok}),'neurons',len({x[0]['pole'][:-1] for x in ok}))
print('birth distribution',sorted(C.Counter(x[3] for x in ok).items()))
early=[x for x in ok if x[3]<=13]; print('born at or before T_13:',len(early),'flagged',sum(bool(x[0]['flagged']) for x in early))
print('contexts per birth checkpoint',sorted(ctx_at.items()),'total',sum(ctx_at.values()),'checkpoints',len(ctx_at))
main_older=sum(1 for x in ok if any(o['is_main'] and o['present_pct'][x[0]['t_before']] for o in by[x[0]['pole']]))
print('of those, main job present at t_before',main_older)
pos_at=C.Counter()
