"""Replay library for the v6-v9 analyses (data loading, designs, GPR fit, replay evaluation). Run scripts from code/."""

import itertools, numpy as np, pandas as pd, warnings, os
warnings.filterwarnings('ignore')
from scipy.stats import kendalltau
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
DATA='../data/RPB_2_runs_EXP_data.xlsx'   # run scripts from the code/ folder
FACT=['L','G','Lq','N','T']
LEVELS={'L':[0.0,0.2,0.4],'G':[15,25,35],'Lq':[0.1,0.2,0.3],'N':[400,700,1000],'T':[40,50,60]}
RENAME={'Lean loading set (mol/mol)':'L','Gas flow set (m3/h)':'G','Solvent flow set (m3/h)':'Lq','Rotor speed (rpm)':'N','Temperature set (°C)':'T','CO2 removal efficiency (%)':'eta','KGa (s-1)':'kga','CH4 purity, dry (%)':'pur'}
d=pd.read_excel(DATA,'Runs').rename(columns=RENAME)
for c in ['eta','kga','pur']: d[c]=pd.to_numeric(d[c],errors='coerce')
d['lnkga']=np.log(d['kga'])
SOLVS=['MEA30','MEA24/PZ6','MEA18/PZ12','MDEA24/PZ6']
def solvent_arrays(s,resp):
    g=d[d.Solvent==s].pivot_table(index=FACT,columns='Run',values=resp,aggfunc='first',dropna=False)
    full=pd.MultiIndex.from_product([LEVELS[f] for f in FACT],names=FACT); g=g.reindex(full)
    X=np.array([[LEVELS[f].index(v)-1 for f,v in zip(FACT,idx)] for idx in g.index],float)
    Y=g[[1,2]].values.astype(float); return X,Y,Y.mean(1)
def bbd(k=5):
    pts=[]
    for i,j in itertools.combinations(range(k),2):
        for a,b in itertools.product([-1,1],repeat=2):
            p=[0]*k; p[i]=a; p[j]=b; pts.append(tuple(p))
    pts.append(tuple([0]*k)); return pts
def fccd(k=5,half=False):
    fac=list(itertools.product([-1,1],repeat=k))
    if half: fac=[p for p in fac if p[4]==p[0]*p[1]*p[2]*p[3]]
    ax=[]
    for i in range(k):
        for a in [-1,1]:
            p=[0]*k; p[i]=a; ax.append(tuple(p))
    return fac+ax+[tuple([0]*k)]
def ofat(k=5):
    pts=[tuple([0]*k)]
    for i in range(k):
        for a in [-1,1]:
            p=[0]*k; p[i]=a; pts.append(tuple(p))
    return pts
def quad_terms(X):
    k=X.shape[1]; cols=[np.ones(len(X))]+[X[:,i] for i in range(k)]+[X[:,i]**2 for i in range(k)]
    cols+=[X[:,i]*X[:,j] for i,j in itertools.combinations(range(k),2)]; return np.column_stack(cols)
def d_optimal(X,n,rng,n_start=10,model=quad_terms):
    F=model(X); N=len(X); best,bestdet=None,-np.inf
    for _ in range(n_start):
        S=list(rng.choice(N,n,replace=False)); improved=True
        while improved:
            improved=False; cur=np.linalg.slogdet(F[S].T@F[S]+1e-9*np.eye(F.shape[1]))[1]
            for a in range(n):
                for c in range(N):
                    if c in S: continue
                    T=S.copy(); T[a]=c
                    v=np.linalg.slogdet(F[T].T@F[T]+1e-9*np.eye(F.shape[1]))[1]
                    if v>cur+1e-9: S,cur,improved=T,v,True
        if cur>bestdet: best,bestdet=S,cur
    return best
def delta_T(pr):
    Lc=np.linspace(-1,1,81); base=np.array(list(itertools.product([-1,0,1],repeat=3)),float)
    Z=[]
    for l in Lc:
        Xh=np.column_stack([np.full(27,l),base,np.ones(27)]); Xl=Xh.copy(); Xl[:,4]=-1; Z+= [Xh,Xl]
    P=pr(np.vstack(Z)).reshape(len(Lc),2,27)
    return Lc,(P[:,0]-P[:,1]).mean(1)
def lstar(Lc,dT):
    for i in range(len(dT)-1):
        if dT[i]>0>=dT[i+1]:
            lc=Lc[i]+(0-dT[i])*(Lc[i+1]-Lc[i])/(dT[i+1]-dT[i]); return 0.2+0.2*lc
    return np.nan
BASE=np.array(list(itertools.product([-1,0,1],repeat=3)),float)
def fit(Xt,yt,kernel=None):
    if kernel is None:
        k=C(1.0)*Matern(length_scale=np.ones(5),length_scale_bounds=(0.05,50),nu=2.5)+WhiteKernel(0.01,(1e-5,1))
        m=GaussianProcessRegressor(k,normalize_y=True,n_restarts_optimizer=2,random_state=0)
    else: m=GaussianProcessRegressor(kernel,normalize_y=True,optimizer=None)
    return m.fit(Xt,yt)
class Problem:
    def __init__(s,solv,resp):
        s.resp=resp; s.X,s.Y,s.yref=solvent_arrays(solv,resp)
        s.gi={tuple(r.astype(int)):i for i,r in enumerate(s.X)}
        s.valid=~np.isnan(s.Y).any(1); s.lo,s.hi=(0,100) if resp=='eta' else (-np.inf,np.inf)
        s.sig=np.sqrt(np.nanmean((s.Y[:,0]-s.Y[:,1])**2)/2)
        if resp=='eta':
            X,ym=s.X,s.yref
            s.ref_rank=[np.ptp([ym[X[:,j]==v].mean() for v in (-1,0,1)]) for j in range(5)]
            look=lambda Z:np.array([ym[s.gi[tuple(r.astype(int))]] for r in Z])
            s.ref_c={l:s.combo(look,l) for l in (-1,1)}; s.amb={l:np.abs(s.ref_c[l])<2*s.sig for l in (-1,1)}
    def combo(s,pr,l):
        Xh=np.column_stack([np.full(27,l),BASE,np.ones(27)]); Xl=Xh.copy(); Xl[:,4]=-1; return pr(Xh)-pr(Xl)
    def train(s,idx,R):
        idx=np.asarray(idx); y=s.Y[idx,R[idx]]; ok=~np.isnan(y); return s.X[idx[ok]],y[ok]
    def evaluate(s,m,R):
        pr=lambda Z:np.clip(m.predict(Z),s.lo,s.hi); p=pr(s.X); v=s.valid
        res=dict(rmse=np.sqrt(np.mean((p[v]-s.yref[v])**2)),mean_pred=p.mean())
        if s.resp=='eta':
            Lc,dT=delta_T(pr); res['rev']=bool(dT[0]>0 and dT[-1]<0); res['Lstar']=lstar(Lc,dT)
            ok=[(np.sign(s.combo(pr,l))==np.sign(s.ref_c[l]))[~s.amb[l]] for l in (-1,1)]
            res['rev_combo']=float(np.mean(np.concatenate(ok)))
            rank=[np.ptp([p[s.X[:,j]==lv].mean() for lv in (-1,0,1)]) for j in range(5)]
            res['tau']=kendalltau(rank,s.ref_rank)[0]
            res['top3']=bool(list(np.argsort(rank)[::-1][:3])==list(np.argsort(s.ref_rank)[::-1][:3]))
        return res
    def run_al(s,idx0,R,nmax,rec):
        idx=list(idx0); kern=None; out={}
        while len(idx)<nmax:
            Xt,yt=s.train(idx,R)
            if kern is None or len(idx)%10==0: m=fit(Xt,yt); kern=m.kernel_
            else: m=fit(Xt,yt,kern)
            sd=m.predict(s.X,return_std=True)[1]; sd[idx]=-1; idx.append(int(np.argmax(sd)))
            if len(idx) in rec and len(idx)>len(idx0): out[len(idx)]=s.evaluate(fit(*s.train(idx,R)),R)
        return out
