"""Fig. S1: strategy x surrogate matrix (efficiency, fixed hyperparameters of Table 6).
Usage (from code/): python run_models.py <absorbent> <seed_from> <seed_to>
"""
import sys, os, json, time, warnings, itertools
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from common import *

warnings.filterwarnings('ignore')
SOLV, S0, S1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
d = load(); X, Y, yref = solvent_arrays(d, SOLV, 'eta'); gi = grid_index(X)
lg = lambda p: np.log(np.clip(p, .5, 99.5) / (100 - np.clip(p, .5, 99.5)))
il = lambda z: 100 / (1 + np.exp(-z))
Fq = quad_terms(X)


def m_gpr(idx, y, s):
    k = C(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(X[idx], y).predict(X)


def m_rsm(idx, y, s):
    return il(Fq @ np.linalg.lstsq(Fq[idx], lg(y), rcond=None)[0])


def m_rf(idx, y, s):
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=s, n_jobs=1).fit(X[idx], y).predict(X)


def m_xgb(idx, y, s):
    return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=1.0,
                        random_state=s, n_jobs=1, verbosity=0).fit(X[idx], y).predict(X)


def m_ann(idx, y, s):
    mu, sd = y.mean(), y.std() + 1e-9; preds = []
    for r in range(3):   # small ensemble of initialisations
        m = MLPRegressor(hidden_layer_sizes=(32, 16), activation='tanh', solver='lbfgs', alpha=1e-3, max_iter=4000, random_state=100 * s + r)
        preds.append(m.fit(X[idx], (y - mu) / sd).predict(X) * sd + mu)
    return np.mean(preds, axis=0)


MODELS = {'GPR': m_gpr, 'RSM': m_rsm, 'RF': m_rf, 'XGBoost': m_xgb, 'ANN': m_ann}
dopt = json.load(open('../results/dopt.json'))
fixed = {'Half-FCCD': [gi[p] for p in fccd(half=True)], 'BBD': [gi[p] for p in bbd()], 'FCCD': [gi[p] for p in fccd()],
         'D-optimal': dopt['41']}
rows = []; t0 = time.time()
for s in range(S0, S1):
    rng = np.random.default_rng(1000 + s); R = rng.integers(0, 2, 243); perm = rng.permutation(243)
    sets = {(k, len(v)): v for k, v in fixed.items()}
    sets.update({('Random', n): perm[:n] for n in (27, 41, 60, 100, 150)})
    for (st, n), idx in sets.items():
        idx = np.asarray(idx); y = Y[idx, R[idx]]
        for mn, fn in MODELS.items():
            p = np.clip(fn(idx, y, s), 0, 100)
            rows.append(dict(solvent=SOLV, seed=s, strategy=st, n=n, model=mn, rmse=np.sqrt(np.mean((p - yref) ** 2))))
    print(SOLV, s, f'{time.time()-t0:.0f}s', flush=True)
out = '../results/models.csv'
pd.DataFrame(rows).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
