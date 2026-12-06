"""Paper 2 v8 — model performance on the full factorial (5-fold CV), parity/residual data, SHAP.
Run from the code/ folder: python models_cv.py
"""
import os, sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import p2lib as L
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
OUT = '../results'; os.makedirs(OUT, exist_ok=True); os.makedirs('../figures', exist_ok=True)

def rsm_fit(Xt, yt):
    p = np.clip(yt, 0.5, 99.5) / 100; z = np.log(p / (1 - p))
    beta, *_ = np.linalg.lstsq(L.quad_terms(Xt), z, rcond=None)
    return lambda Z: 100 / (1 + np.exp(-L.quad_terms(Z) @ beta))

def ann_fit(Xt, yt):
    sc = StandardScaler().fit(yt[:, None]); ys = sc.transform(yt[:, None]).ravel(); ms = []
    for s in range(3):
        ms.append(MLPRegressor(hidden_layer_sizes=(32, 16), activation='tanh', alpha=1e-3, solver='lbfgs', max_iter=4000, random_state=s).fit(Xt, ys))
    return lambda Z: sc.inverse_transform(np.mean([m.predict(Z) for m in ms], 0)[:, None]).ravel()

def xgb_fit(Xt, yt):
    m = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0, verbosity=0).fit(Xt, yt)
    return m.predict

def rf_fit(Xt, yt):
    m = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0).fit(Xt, yt); return m.predict

def gpr_fit(Xt, yt):
    m = L.fit(Xt, yt); return m.predict

MODELS = {'GPR': gpr_fit, 'RSM': rsm_fit, 'ANN': ann_fit, 'XGBoost': xgb_fit, 'RF': rf_fit}
rows, preds = [], []
for resp in ('eta', 'lnkga'):
    for sv in L.SOLVS:
        X, Y, ym = L.solvent_arrays(sv, resp)
        R = np.random.default_rng(1000).integers(0, 2, 243)          # replicate allocation of seed 0
        ytr = Y[np.arange(243), R]
        ok = ~np.isnan(ytr) & ~np.isnan(ym)
        floor = np.sqrt(np.nanmean((Y[:, 0] - Y[:, 1]) ** 2) / 2) / np.sqrt(2)
        kf = KFold(5, shuffle=True, random_state=0)
        for name, f in MODELS.items():
            if resp == 'lnkga' and name == 'RSM':
                fitf = lambda Xt, yt: (lambda b: (lambda Z: L.quad_terms(Z) @ b))(np.linalg.lstsq(L.quad_terms(Xt), yt, rcond=None)[0])
            else:
                fitf = f
            oof = np.full(243, np.nan)
            for tr, te in kf.split(X):
                tr = tr[ok[tr]]
                pr = fitf(X[tr], ytr[tr])(X[te])
                if resp == 'eta': pr = np.clip(pr, 0, 100)
                oof[te] = pr
            v = ok
            e = oof[v] - ym[v]
            rmse = np.sqrt(np.mean(e ** 2)); mae = np.mean(np.abs(e))
            r2 = 1 - np.sum(e ** 2) / np.sum((ym[v] - ym[v].mean()) ** 2)
            rows.append(dict(resp=resp, solvent=sv, model=name, R2=r2, RMSE=rmse, MAE=mae, floor=floor, ratio=rmse / floor, n=int(v.sum())))
            for i in np.where(v)[0]:
                preds.append(dict(resp=resp, solvent=sv, model=name, idx=int(i), y=ym[i], yhat=oof[i]))
        print(resp, sv, 'done', flush=True)
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/cv_metrics.csv', index=False)
pd.DataFrame(preds).to_csv(f'{OUT}/cv_predictions.csv', index=False)
# pooled metrics over absorbents
P = pd.DataFrame(preds)
pool = []
for (resp, m), g in P.groupby(['resp', 'model']):
    e = g.yhat - g.y; pool.append(dict(resp=resp, model=m, R2=1 - np.sum(e ** 2) / np.sum((g.y - g.y.mean()) ** 2), RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e))))
pd.DataFrame(pool).to_csv(f'{OUT}/cv_metrics_pooled.csv', index=False)
print(T.round(4).to_string()); print(pd.DataFrame(pool).round(4).to_string())
