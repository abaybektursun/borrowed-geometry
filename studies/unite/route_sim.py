# Model-free check of the upstream statistic: attribution vector A(x) = a(x) * load, for a pole selected on its own firing.
# Scenarios have known ground truth. No weights, no model.
import numpy as np, sys
rng=np.random.default_rng(7)
N=1500; TOPICS=300; SET=30; M=4.0; POOL=60000; BATCH=4000; TOP=50
def topic_sets(share=0.0):
    sets=[rng.choice(N,SET,replace=False) for _ in range(TOPICS)]
    if share>0:
        k=int(SET*share); sets[1][:k]=sets[0][:k]
    return sets
def draw(n,sets):
    t=rng.integers(0,TOPICS,n); a=rng.laplace(0,0.5,(n,N))
    for i,tt in enumerate(t): a[i,sets[tt]]+=M*(1+0.3*rng.standard_normal(SET))
    return a,t
def row(kind,sets):
    l=rng.normal(0,0.1,N)                    # weak distributed load
    if kind=='none': l=rng.normal(0,0.3,N)
    else:
        l[sets[0]]+=1.0; l[sets[1]]+=1.0
    return l
def top(l,sets):
    keepA=[];keepT=[];keepF=[]
    for _ in range(POOL//BATCH):
        a,t=draw(BATCH,sets); f=a@l
        keepA.append(a);keepT.append(t);keepF.append(f)
        A=np.concatenate(keepA);T=np.concatenate(keepT);F=np.concatenate(keepF)
        i=np.argsort(-F)[:TOP*3]; keepA=[A[i]];keepT=[T[i]];keepF=[F[i]]
    return keepA[0],keepT[0],keepF[0]
def stat(XA,XB,l,e1,e2):
    A=XA*l-e1; A2=XA*l-e2; B=XB*l-e1; B2=XB*l-e2
    def W(U,V):
        G=U@V.T; n=len(U); return (G.sum()-np.trace(G))/(n*(n-1))
    wa=W(A,A2); wb=W(B,B2); x=(XA*l-e1).dot(((XB*l-e2)).T).mean()
    if wa<=0 or wb<=0: return np.nan,wa,wb,x
    return x/np.sqrt(wa*wb),wa,wb,x
def run(kind,share,nA,nB,reps=12):
    out=[];cos=[]
    for r in range(reps):
        sets=topic_sets(share)
        l=row(kind,sets); lf=row('foreign' if kind!='none' else 'none',[rng.choice(N,SET,replace=False) for _ in range(2)])
        X,T,F=top(l,sets)
        if kind=='none':
            idx=rng.permutation(TOP); XA=X[idx[:nA]];XB=X[idx[nA:nA+nB]]
        else:
            ia=np.where(T==0)[0];ib=np.where(T==1)[0]
            if len(ia)<nA or len(ib)<nB: continue
            XA=X[ia[:nA]];XB=X[ib[:nB]]
        ref,_=draw(400,sets)
        e1o=(ref[:200]*l).mean(0);e2o=(ref[200:]*l).mean(0);e1f=(ref[:200]*lf).mean(0);e2f=(ref[200:]*lf).mean(0)
        to,*_=stat(XA,XB,l,e1o,e2o); tf,*_=stat(XA,XB,lf,e1f,e2f)
        ma=(XA*l-e1o).mean(0);mb=(XB*l-e1o).mean(0); c=ma@mb/np.linalg.norm(ma)/np.linalg.norm(mb)
        out.append((to,tf));cos.append(c)
    o=np.array(out); return np.nanmedian(o[:,0]),np.nanmedian(o[:,1]),np.nanmedian(cos),len(o)
print('scenario                          nA nB  T_own  T_foreign  cos(means)  reps')
for name,kind,share in [('no jobs, selection only','none',0),('packed: disjoint input sets','two',0),('generalized: 10% shared inputs','two',0.1),('generalized: 30% shared inputs','two',0.3),('generalized: 60% shared inputs','two',0.6)]:
    for nA,nB in [(13,7),(7,3)]:
        t,f,c,n=run(kind,share,nA,nB)
        print(f'{name:33s} {nA:2d} {nB:2d}  {t:5.2f}  {f:8.2f}  {c:9.2f}  {n}')
