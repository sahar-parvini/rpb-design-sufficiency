"""Sensitivity of the biomethane-window budget to the purity threshold and to the width of the excluded band
(level-set AL vs random sampling, 30 seeds). Usage: python run_ls_sens.py <absorbent>"""
import sys, os, warnings
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from common import *
warnings.filterwarnings('ignore')
SOLV = sys.argv[1]; d = load(); X, Y, yref = solvent_arrays(d, SOLV, 'pur')
def fit(Xt, yt, kernel=None):
    if kernel is None:
        k = C(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
        return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(Xt, yt)
    return GaussianProcessRegressor(kernel, normalize_y=True, optimizer=None).fit(Xt, yt)
def ba(p, t, keep):
    q, tt = p[keep], t[keep]
    s = np.mean(q[tt]) if tt.any() else np.nan; sp = np.mean(~q[~tt]) if (~tt).any() else np.nan
    return np.nanmean([s, sp])
REC = {15, 21, 27, 35, 41, 50, 60, 80, 100}; RB = [15, 21, 27, 35, 41, 50, 60, 80, 100, 150]
rows = []
for THR in (97.0, 97.5, 98.0):
    truth = yref >= THR
    for s in range(30):
        rng = np.random.default_rng(1000 + s); R = rng.integers(0, 2, 243); perm = rng.permutation(243)
        tr = lambda idx: (X[np.asarray(idx)], Y[np.asarray(idx), R[np.asarray(idx)]])
        def score(m, lab, n):
            p = np.clip(m.predict(X), 0, 100) >= THR
            rows.append(dict(thr=THR, seed=s, strategy=lab, n=n, window=int(truth.sum()),
                             **{f'ba_{b}': ba(p, truth, np.abs(yref - THR) >= b) for b in (0.0, 0.3, 0.6, 0.9)}))
        for n in RB: score(fit(*tr(perm[:n])), 'Random', n)
        idx = list(perm[:10]); kern = None
        while len(idx) < 100:
            Xt, yt = tr(idx)
            if kern is None or len(idx) % 10 == 0: m = fit(Xt, yt); kern = m.kernel_
            else: m = fit(Xt, yt, kern)
            mu, sd = m.predict(X, return_std=True); a = 1.96 * sd - np.abs(mu - THR); a[idx] = -np.inf; idx.append(int(np.argmax(a)))
            if len(idx) in REC: score(fit(*tr(idx)), 'LS', len(idx))
    print(SOLV, THR, flush=True)
pd.DataFrame(rows).assign(solvent=SOLV).to_csv(f'../results/ls_sens_{SOLV.replace("/", "-")}.csv', index=False)
