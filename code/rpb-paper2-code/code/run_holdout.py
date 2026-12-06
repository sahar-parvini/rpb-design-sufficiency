"""Common held-out test set (fixed before any selection) for a paired comparison of strategies.
Usage (from code/): python run_holdout.py <eta|pur> <absorbent> <seed_from> <seed_to>
eta: 49 conditions (20%) drawn at random and withheld; strategies select from the other 194;
     RMSE on the test set vs replicate means; reference = GPR trained on all 194 pool conditions.
pur: 20% of the conditions outside the +/-0.6 mol% band withheld, stratified by class (>= 1 window
     condition); scored on the withheld conditions (confusion counts) plus window discovery.
Writes ../results/ho_<task>_<absorbent>.csv
"""
import sys, os, time, warnings
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from common import *

warnings.filterwarnings('ignore')
TASK, SOLV, S0, S1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = load()
X, Y, yref = solvent_arrays(d, SOLV, 'eta' if TASK == 'eta' else 'pur')
gi = grid_index(X)
THR, BAND = 97.5, 0.6
truth = yref >= THR; clear = np.abs(yref - THR) >= BAND
OUT = f'../results/ho_{TASK}_{SOLV.replace("/", "-")}.csv'


def fit(Xt, yt, kernel=None):
    if kernel is None:
        k = C(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
        return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(Xt, yt)
    return GaussianProcessRegressor(kernel, normalize_y=True, optimizer=None).fit(Xt, yt)


designs = {'OFAT': [gi[p] for p in ofat()], 'FCCD-half': [gi[p] for p in fccd(half=True)],
           'BBD': [gi[p] for p in bbd()], 'FCCD': [gi[p] for p in fccd()]}
RB = [11, 15, 21, 27, 35, 41, 50, 60, 80, 100, 150]
REC = set([15, 21, 27, 35, 41, 50, 60, 80, 100, 150])
AMAX = 150 if TASK == 'eta' else 100
rows = []; t0 = time.time()
for s in range(S0, S1):
    R = np.random.default_rng(1000 + s).integers(0, 2, 243)       # same replicate allocation as the replay
    rt = np.random.default_rng(5000 + s)
    if TASK == 'eta':
        test = rt.choice(243, 49, replace=False)
    else:
        pos = np.where(clear & truth)[0]; neg = np.where(clear & ~truth)[0]
        test = np.r_[rt.choice(pos, max(1, round(0.2 * len(pos))), replace=False), rt.choice(neg, round(0.2 * len(neg)), replace=False)]
    intest = np.zeros(243, bool); intest[test] = True
    pool = np.where(~intest)[0]
    perm = pool[rt.permutation(len(pool))]
    tr = lambda idx: (X[np.asarray(idx)], Y[np.asarray(idx), R[np.asarray(idx)]])
    win_pool = np.where(~intest & clear & truth)[0]

    def score(m, lab, idx):
        p = np.clip(m.predict(X[test]), 0, 100)
        r = dict(seed=s, strategy=lab, n=len(idx))
        if TASK == 'eta':
            r['rmse_test'] = float(np.sqrt(np.mean((p - yref[test]) ** 2)))
        else:
            q, t = p >= THR, truth[test]
            r.update(tp=int(np.sum(q & t)), fn=int(np.sum(~q & t)), fp=int(np.sum(q & ~t)), tn=int(np.sum(~q & ~t)),
                     n_pos_test=int(t.sum()), win_pool=len(win_pool),
                     win_queried=int(np.isin(win_pool, idx).sum()))
        rows.append(r)

    score(fit(*tr(pool)), 'Pool-all', pool)                      # dense reference (all 194 pool conditions)
    for k, v in designs.items():
        idx = [i for i in v if not intest[i]]; score(fit(*tr(idx)), k, idx)
    for n in RB:
        score(fit(*tr(perm[:n])), 'Random', perm[:n])
    acq = ['AL-unc'] + (['LS'] if TASK == 'pur' else [])
    for a in acq:
        idx = list(perm[:10]); kern = None
        while len(idx) < AMAX:
            Xt, yt = tr(idx)
            if kern is None or len(idx) % 10 == 0:
                m = fit(Xt, yt); kern = m.kernel_
            else:
                m = fit(Xt, yt, kern)
            mu, sd = m.predict(X, return_std=True)
            crit = sd.copy() if a == 'AL-unc' else 1.96 * sd - np.abs(mu - THR)
            crit[idx] = -np.inf; crit[intest] = -np.inf
            idx.append(int(np.argmax(crit)))
            if len(idx) in REC:
                score(fit(*tr(idx)), a, idx)
    print(TASK, SOLV, s, f'{time.time() - t0:.0f}s', flush=True)
pd.DataFrame(rows).assign(solvent=SOLV).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
