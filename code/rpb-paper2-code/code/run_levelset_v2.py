"""Biomethane window (Fig. 8, Table 9): recovery of conditions with outlet CH4 purity >= 97.5 mol% (dry).
Usage (from code/): python run_levelset.py <absorbent> <seed_from> <seed_to>
Appends rows to ../results/ls_<absorbent>.csv
"""
import sys, os, time, json, warnings
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from common import *

warnings.filterwarnings('ignore')
SOLV, S0, S1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
THR, BAND = 97.5, 0.6
os.makedirs('../results', exist_ok=True)
OUT = f'../results/v2_ls_{SOLV.replace("/", "-")}.csv'
d = load()
X, Y, yref = solvent_arrays(d, SOLV, 'pur')
gi = grid_index(X)
truth = yref >= THR
clear = np.abs(yref - THR) >= BAND


def fit(Xt, yt, kernel=None):
    if kernel is None:
        k = C(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
        return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(Xt, yt)
    return GaussianProcessRegressor(kernel, normalize_y=True, optimizer=None).fit(Xt, yt)


def _ba(q, t):
    sens = np.mean(q[t]) if t.any() else np.nan
    spec = np.mean(~q[~t]) if (~t).any() else np.nan
    return sens, spec, np.nanmean([sens, spec])


def score(m, idx):
    p = np.clip(m.predict(X), 0, 100) >= THR
    t, q = truth[clear], p[clear]
    sens, spec, ba = _ba(q, t)
    _, _, ba_all = _ba(p, truth)
    un = np.ones(243, bool); un[np.asarray(idx)] = False
    m2 = clear & un
    su, sp_u, ba_unq = _ba(p[m2], truth[m2])
    return dict(bacc=ba, sens=sens, spec=spec, bacc_all=ba_all, bacc_unq=ba_unq, sens_unq=su, spec_unq=sp_u,
                tp=int(np.sum(q & t)), fn=int(np.sum(~q & t)), fp=int(np.sum(q & ~t)), tn=int(np.sum(~q & ~t)),
                n_err_clear=int(np.sum(q != t)), n_err_band=int(np.sum(p[~clear] != truth[~clear])),
                n_in_window=int(np.sum(truth[np.asarray(idx)])))


designs = {'OFAT': [gi[p] for p in ofat()], 'FCCD-half': [gi[p] for p in fccd(half=True)],
           'BBD': [gi[p] for p in bbd()], 'FCCD': [gi[p] for p in fccd()]}
for n, idx in json.load(open('../results/dopt.json')).items():
    designs[f'Dopt-{n}'] = idx
RAND_B = [11, 15, 21, 27, 35, 41, 50, 60, 80, 100, 150, 243]
REC = {15, 21, 27, 30, 35, 41, 50, 60, 80, 100}

t0 = time.time(); rows = []
for s in range(S0, S1):
    rng = np.random.default_rng(1000 + s)
    R = rng.integers(0, 2, 243); perm = rng.permutation(243)
    tr = lambda idx: (X[np.asarray(idx)], Y[np.asarray(idx), R[np.asarray(idx)]])
    for name, idx in designs.items():
        rows.append(dict(strategy=name.split('-')[0] if name.startswith('Dopt') else name, n=len(idx), seed=s, **score(fit(*tr(idx)), idx)))
    for n in RAND_B:
        rows.append(dict(strategy='Random', n=n, seed=s, **score(fit(*tr(perm[:n])), perm[:n])))
    for lab, acq, idx0 in (('AL-unc', 'unc', list(perm[:10])), ('LS-rand10', 'str', list(perm[:10])),
                           ('LS-FCCDhalf', 'str', list(designs['FCCD-half']))):
        idx = list(idx0); kern = None
        while len(idx) < 100:
            Xt, yt = tr(idx)
            if kern is None or len(idx) % 10 == 0:
                m = fit(Xt, yt); kern = m.kernel_
            else:
                m = fit(Xt, yt, kern)
            mu, sd = m.predict(X, return_std=True)
            a = sd if acq == 'unc' else 1.96 * sd - np.abs(mu - THR)   # straddle (Bryan et al. 2005)
            a[idx] = -np.inf
            idx.append(int(np.argmax(a)))
            if len(idx) in REC and len(idx) > len(idx0):
                rows.append(dict(strategy=lab, n=len(idx), seed=s, **score(fit(*tr(idx)), idx)))
    print(f'{SOLV} seed {s} ({time.time()-t0:.0f}s)', flush=True)
df = pd.DataFrame(rows); df['solvent'] = SOLV
df.to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
