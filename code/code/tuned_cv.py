"""Nested CV: inner 3-fold grid search for ANN, XGBoost, RF; GPR predictive-interval coverage (efficiency)."""
import os,sys,itertools,warnings,numpy as np,pandas as pd; warnings.filterwarnings('ignore')
import p2lib as L
os.makedirs('../results', exist_ok=True); os.makedirs('../figures', exist_ok=True)
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
def ann(p):
    def f(Xt,yt):
        sc=StandardScaler().fit(yt[:,None]); ys=sc.transform(yt[:,None]).ravel()
        ms=[MLPRegressor(hidden_layer_sizes=p['h'],activation='tanh',alpha=p['a'],solver='lbfgs',max_iter=4000,random_state=s).fit(Xt,ys) for s in range(3)]
        return lambda Z: sc.inverse_transform(np.mean([m.predict(Z) for m in ms],0)[:,None]).ravel()
    return f
def xgb(p):
    return lambda Xt,yt: XGBRegressor(n_estimators=p['n'],max_depth=p['d'],learning_rate=p['lr'],subsample=0.8,random_state=0,verbosity=0).fit(Xt,yt).predict
def rf(p):
    return lambda Xt,yt: RandomForestRegressor(n_estimators=300,min_samples_leaf=p['leaf'],max_features=p['mf'],random_state=0).fit(Xt,yt).predict
GRID={'ANN':(ann,[dict(h=h,a=a) for h in [(16,8),(32,16),(64,32)] for a in [1e-4,1e-3,1e-2]]),
      'XGBoost':(xgb,[dict(n=n,d=d,lr=lr) for n in [300,800] for d in [2,3,4,6] for lr in [0.03,0.1]]),
      'RF':(rf,[dict(leaf=l,mf=m) for l in [1,2,5] for m in [1.0,0.6,0.4]])}
rows=[];cov=[]
for sv in L.SOLVS:
    X,Y,ym=L.solvent_arrays(sv,'eta'); R=np.random.default_rng(1000).integers(0,2,243); ytr=Y[np.arange(243),R]
    floor=np.sqrt(np.mean((Y[:,0]-Y[:,1])**2)/2)/np.sqrt(2)
    kf=KFold(5,shuffle=True,random_state=0)
    for name,(mk,grid) in GRID.items():
        oof=np.zeros(243); chosen=[]
        for tr,te in kf.split(X):
            best=None
            for p in grid:
                e=[]
                for a,b in KFold(3,shuffle=True,random_state=1).split(tr):
                    pr=mk(p)(X[tr[a]],ytr[tr[a]])(X[tr[b]]); e.append(np.mean((pr-ytr[tr[b]])**2))
                if best is None or np.mean(e)<best[0]: best=(np.mean(e),p)
            chosen.append(str(best[1])); oof[te]=np.clip(mk(best[1])(X[tr],ytr[tr])(X[te]),0,100)
        e=oof-ym; rows.append(dict(solvent=sv,model=name+' (tuned)',RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(np.abs(e)),R2=1-np.sum(e**2)/np.sum((ym-ym.mean())**2),ratio=np.sqrt(np.mean(e**2))/floor,params='; '.join(chosen)))
        print(sv,name,round(rows[-1]['RMSE'],3),flush=True)
    # GPR coverage
    mu=np.zeros(243);sd=np.zeros(243)
    for tr,te in kf.split(X):
        m=L.fit(X[tr],ytr[tr]); a,b=m.predict(X[te],return_std=True); mu[te]=a; sd[te]=b
    z=(ym-mu)/sd
    cov.append(dict(solvent=sv,cover95=np.mean(np.abs(z)<=1.96),cover68=np.mean(np.abs(z)<=1.0),median_sd=np.median(sd)))
    print(cov[-1],flush=True)
pd.DataFrame(rows).to_csv('../results/cv_tuned.csv',index=False); pd.DataFrame(cov).to_csv('../results/gpr_coverage.csv',index=False)
print(pd.DataFrame(rows)[['solvent','model','RMSE','MAE','R2','ratio']].round(3).to_string()); print(pd.DataFrame(cov).round(3))
