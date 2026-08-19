import json, html as H
d = json.load(open('data/map_data.json'))
U, P = d['units'], d['probes']
ABILITY = {'vqa':'Visual Q&A','ocr':'Read text in image','grounding':'Locate object','caption':'Describe image',
           'text_recall':'Text knowledge','reading':'Read a passage','text_ppl':'Text fluency','control':'Robot control'}
READOUT = {'forced_choice':'multiple-choice','generation':'free answer','cloze':'fill-in','mcq':'multiple-choice',
           'ppl':'perplexity','task_native':'success rate'}
COMP = {'lm':'language model','vision':'vision tower','projector':'projector','embedding':'embedding','expert':'action expert'}
def probe_label(p):
    a,b,c = p.split('/')
    if a=='behavior': return f"{ABILITY[b]} ({READOUT[c]})"
    if a=='weights':  return f"weights moved? — {COMP[b]}"
    if a=='geometry': return f"weight structure — {COMP[b]}"
    if a=='features': return f"internal features — layer {b[1:]}"
    if a=='dynamics': return {'film':'during-training film','relearn':'relearning speed'}[b]
    if b=='locus': return 'cause-tracing: layer patching'
    return f"cause-tracing: {c} swap"
def short_col(p):
    a,b,c = p.split('/')
    if a=='behavior':
        base={'vqa':'VQA','ocr':'OCR','grounding':'Loc','caption':'Cap','text_recall':'Know','reading':'Read','text_ppl':'Flu','control':'Ctrl'}[b]
        suf={'forced_choice':' mc','generation':' fr','cloze':' fi','mcq':' mc','ppl':'','task_native':''}[c]
        return base+suf
    if a in ('weights','geometry'): return {'lm':'LM','vision':'Vis','projector':'Prj','embedding':'Emb','expert':'Exp'}[b]
    if a=='features': return b
    if a=='dynamics': return {'film':'film','relearn':'relearn'}[b]
    if b=='locus': return 'patch'
    return {'embedding':'emb swap','projector':'prj swap'}[c]
GROUPS = [('Abilities',[p for p in P if p.startswith('behavior/')]),
          ('Weights',[p for p in P if p.startswith('weights/')]),
          ('Structure',[p for p in P if p.startswith('geometry/')]),
          ('Features',[p for p in P if p.startswith('features/')]),
          ('Film',[p for p in P if p.startswith('dynamics/')]),
          ('Cause',[p for p in P if p.startswith('mechanism/')])]
ROWS = [('Starting points',['gemma-2b','pg1']),
        ('24 task fine-tunes',sorted(u for u in U if u.startswith('ft-'))),
        ('Robot models',['pi0','pi05']),
        ('Built for this study',['u3','u3c','u4']),
        ('Controls',['stitch0','matched_dw','rand_dec'])]
UNAME = {'gemma-2b':'Gemma 2B (text-only base)','pg1':'PaliGemma (vision-language)','pi0':'π0 (robot)','pi05':'π0.5 (robot)',
         'u3':'ours: PaliGemma + robot head','u3c':'ours: same + web data','u4':'ours: random start','stitch0':'stitched control',
         'matched_dw':'noise-damaged control','rand_dec':'random-weights control'}
def uname(u): return UNAME.get(u, u.replace('ft-','') + ' fine-tune')
SCLASS = {'●':'m','○':'x','▪':'n','◇':'r'}
SWORD  = {'●':'measured','○':'ran, but invalid','▪':'not applicable','◇':'excluded by pre-set rule'}
def esc(s): return H.escape(s, quote=True)
cells=[]
for gname, gunits in ROWS:
    cells.append(f'<div class="rowgroup">{gname}</div>')
    for u in gunits:
        cells.append(f'<div class="rl" data-tip="{esc(uname(u))}">{esc(uname(u))}</div>')
        for gi,(_, gp) in enumerate(GROUPS):
            for p in gp:
                c = U[u].get(p)
                if c is None: cells.append('<div class="cell n"></div>'); continue
                tip = f"{uname(u)} — {probe_label(p)}: {SWORD[c['s']]}. {c['v']}"
                cells.append(f'<div class="cell {SCLASS[c["s"]]}" data-tip="{esc(tip)}"></div>')
            if gi < len(GROUPS)-1: cells.append('<div class="gsp"></div>')
colheads=[]; gheads=[]
for gi,(gn,gp) in enumerate(GROUPS):
    gheads.append(f'<div class="gh" style="grid-column: span {len(gp)}">{gn}</div>')
    for p in gp: colheads.append(f'<div class="ch" data-tip="{esc(probe_label(p))}">{short_col(p)}</div>')
    if gi < len(GROUPS)-1: gheads.append('<div class="gsp"></div>'); colheads.append('<div class="gsp"></div>')
coltemplate = ' '.join(('repeat(%d, 16px)' % len(gp)) + (' 8px' if gi < len(GROUPS)-1 else '') for gi,(_,gp) in enumerate(GROUPS))
FAM = {'aokvqa-da':'Q&A','aokvqa-mc':'Q&A','vqav2':'Q&A','gqa':'Q&A','okvqa':'Q&A','vizwizvqa':'Q&A','ai2d':'Q&A','science-qa':'Q&A','tallyqa':'Q&A','nlvr2':'Q&A','rsvqa-hr':'Q&A','rsvqa-lr':'Q&A',
       'docvqa':'text-in-image','infovqa':'text-in-image','ocrvqa':'text-in-image','stvqa':'text-in-image','textvqa':'text-in-image',
       'cococap':'captioning','coco35l':'captioning','scicap':'captioning','screen2words':'captioning','textcaps':'captioning','widgetcap':'captioning',
       'refcoco-seg':'locating'}
FTS = sorted((u for u in U if u.startswith('ft-')), key=lambda u:(['Q&A','text-in-image','captioning','locating'].index(FAM[u[3:]]), u))
VCLASS={'retained':'v3','partial':'v2','consumed':'v1'}
def f3grid(readout):
    out=[]; lastfam=None
    for u in FTS:
        fam=FAM[u[3:]]
        if fam!=lastfam:
            out.append(f'<div class="fam">trained on: {fam}</div>'); lastfam=fam
        out.append(f'<div class="rl">{u[3:]}</div>')
        for f in ['vqa','ocr','caption','grounding']:
            c=U[u].get(f'behavior/{f}/{readout}',{})
            v=c.get('v','').split(' —')[0].split(' (')[0].strip()
            if c.get('s')=='○':
                out.append(f'<div class="cell inv" data-tip="{esc(uname(u))} — {ABILITY[f]}: ran, but invalid (pre-set power check failed)"></div>')
            else:
                cls=VCLASS.get(v,'v2'); word={'v3':'kept','v2':'partly kept','v1':'lost'}[cls]
                out.append(f'<div class="cell {cls}" data-tip="{esc(uname(u))} — {ABILITY[f]}: {word}"></div>')
    return '\n'.join(out)

SHORTG = {'Abilities':'Abilities (behavior tests)','Weights':'Weights moved?','Structure':'Weight structure','Features':'Internal features','Film':'Training film','Cause':'Cause-tracing'}
srows=[]
srows.append('<div></div>' + ''.join(f'<div class="shead">{SHORTG[gn]}</div>' for gn,_ in GROUPS))
for gname, gunits in ROWS:
    srows.append(f'<div class="srl">{gname} <span style="color:var(--muted)">({len(gunits)})</span></div>')
    for gn, gp in GROUPS:
        cnt = {'m':0,'x':0,'n':0,'r':0}
        for u in gunits:
            for p in gp:
                c = U[u].get(p)
                if c: cnt[SCLASS[c['s']]] += 1
        tot = sum(cnt.values())
        segs = ''.join(f'<i style="width:{100*cnt[k]/tot:.1f}%; background:var(--{v})"></i>'
                       for k,v in [('m','measured'),('x','invalid'),('r','rule'),('n','na')] if cnt[k])
        tip = f"{gname} × {SHORTG[gn]}: {cnt['m']} measured, {cnt['x']} ran-but-invalid, {cnt['n']} not applicable, {cnt['r']} excluded by rule (of {tot})"
        srows.append(f'<div class="scell" data-tip="{esc(tip)}"><div class="sbar">{segs}</div><div class="scount">{cnt["m"]}/{tot} measured</div></div>')
F1SUMMARY = '\n'.join(srows)

import figs_extra, figs_sibling
page = open('viz_template.html').read()
page = page.replace('%%EXTRACSS%%', figs_extra.EXTRA_CSS).replace('%%EXTRAFIGS%%', figs_extra.all_figs() + '\n' + figs_sibling.all_figs2())
page = (page.replace('%%COLTEMPLATE%%', coltemplate).replace('%%GHEADS%%', ''.join(gheads))
        .replace('%%COLHEADS%%', ''.join(colheads)).replace('%%CELLS%%', '\n'.join(cells))
        .replace('%%F1SUMMARY%%', F1SUMMARY).replace('%%F3MC%%', f3grid('forced_choice')).replace('%%F3GEN%%', f3grid('generation')))
open('lineage_map.html','w').write(page)
assert '%%' not in page
print('OK — bytes:', len(page))
