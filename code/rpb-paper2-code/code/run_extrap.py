"""Extrapolation (Fig. 10). For each factor and each edge level (low/high), train on the 162 conditions that are not
at that edge (one replicate each) and predict the 81 withheld conditions. Models: GPR, quadratic RSM (logit; the
withheld factor enters linearly only, because its square term is not estimable from two levels), random forest.
Interpolation baseline: random 162/81 split.
Usage (from code/): python run_extrap.py <seed_from> <seed_to>      (manuscript: seeds 0-10)
"""
import sys, os, time, warnings, itertools
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from sklearn.ensemble import RandomForestRegressor
from common import *

warnings.filterwarnings('ignore')
S0, S1 = int(sys.argv[1]), int(sys.argv[2])
os.makedirs('../results', exist_ok=True)
d = load()
lg = lambda p: np.log(np.clip(p, .5, 99.5) / (100 - np.clip(p, .5, 99.5)))
il = lambda z: 100 / (1 + np.exp(-z))


def gpr(Xt, yt, Xp):
    k = C(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
    return np.clip(GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=1, random_state=0).fit(Xt, yt).predict(Xp), 0, 100)


def rsm(Xt, yt, Xp, drop_sq=None):
    def F(Z):
        cols = [np.ones(len(Z))] + [Z[:, i] for i in range(5)] + [Z[:, i] ** 2 for i in range(5) if i != drop_sq]
        cols += [Z[:, i] * Z[:, j] for i, j in itertools.combinations(range(5), 2)]
        return np.column_stack(cols)
    b = np.linalg.lstsq(F(Xt), lg(yt), rcond=None)[0]
    return il(F(Xp) @ b)


def rf(Xt, yt, Xp):
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=1).fit(Xt, yt).predict(Xp)


rows = []; t0 = time.time()
for solv in ['MEA30', 'MEA24/PZ6', 'MEA18/PZ12', 'MDEA24/PZ6']:
    X, Y, yref = solvent_arrays(d, solv, 'eta')
    for s in range(S0, S1):
        rng = np.random.default_rng(5000 + s); R = rng.integers(0, 2, 243)
        y1 = Y[np.arange(243), R]
        cases = [(FACT[j], e, X[:, j] != e, j) for j in range(5) for e in (-1, 1)]
        perm = rng.permutation(243); m = np.zeros(243, bool); m[perm[:162]] = True
        cases.append(('interp', 0, m, None))
        for f, e, tr, j in cases:
            te = ~tr
            for name, fn in (('GPR', lambda: gpr(X[tr], y1[tr], X[te])),
                             ('RSM', lambda: rsm(X[tr], y1[tr], X[te], drop_sq=j)),
                             ('RF', lambda: rf(X[tr], y1[tr], X[te]))):
                p = fn()
                rows.append(dict(solvent=solv, seed=s, factor=f, edge=e, model=name,
                                 rmse=np.sqrt(np.mean((p - yref[te]) ** 2)), bias=np.mean(p - yref[te])))
    print(solv, f'{time.time()-t0:.0f}s', flush=True)
out = '../results/extrap.csv'
pd.DataFrame(rows).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
