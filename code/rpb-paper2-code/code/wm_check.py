import os,sys,numpy as np
import p2lib as L, warnings; warnings.filterwarnings('ignore')
THR=97.5
for sv in L.SOLVS:
    X,Y,ym=L.solvent_arrays(sv,'pur'); gi={tuple(p.astype(int)):i for i,p in enumerate(X)}
    truth=ym>=THR; band=np.abs(ym-THR)<0.6
    rng=np.random.default_rng(1000);R=rng.integers(0,2,243);perm=rng.permutation(243)
    tr=lambda idx:(X[np.asarray(idx)],Y[np.asarray(idx),R[np.asarray(idx)]])
    idx=list(perm[:10]);kern=None
    while len(idx)<27:
        Xt,yt=tr(idx)
        if kern is None or len(idx)%10==0: m=L.fit(Xt,yt);kern=m.kernel_
        else: m=L.fit(Xt,yt,kern)
        mu,sd=m.predict(X,return_std=True);a=1.96*sd-np.abs(mu-THR);a[idx]=-np.inf;idx.append(int(np.argmax(a)))
    for lab,sel in (('LS',idx),('HF',[gi[p] for p in L.fccd(half=True)])):
        p=np.clip(L.fit(*tr(sel)).predict(X),0,100)>=THR; err=p!=truth
        print(sv,lab,'win',truth.sum(),'win_clear',(truth&~band).sum(),'err_clear',(err&~band).sum(),'err_band',(err&band).sum(),'sampled_in_window',truth[sel].sum())
