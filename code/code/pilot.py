"""Pilot: one absorbent, efficiency, GPR common surrogate. Checks pipeline, timing and the floor/asymptote logic.
Usage (from code/): python pilot.py MEA30 10"""
import sys, time, warnings
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from common import *

warnings.filterwarnings('ignore')
SOLV = sys.argv[1] if len(sys.argv) > 1 else 'MEA30'
NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 10
d = load()
X, Y, yref = solvent_arrays(d, SOLV, 'eta')
gi = grid_index(X)
floor = np.sqrt(np.nanmean((Y[:, 0] - Y[:, 1]) ** 2) / 2) / np.sqrt(2)


def fit(Xt, yt):
    k = C(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(Xt, yt)


R = None


def evaluate(m):
    p = np.clip(m.predict(X), 0, 100)
    rmse = np.sqrt(np.mean((p - yref) ** 2)); rmse_ho = np.sqrt(np.mean((p - Y[np.arange(243), 1 - R]) ** 2))
    Lc, dT = delta_T(lambda Z: np.clip(m.predict(Z), 0, 100))
    return rmse, rmse_ho, (dT[0] > 0) and (dT[-1] < 0), lstar(Lc, dT)


rows = []; t0 = time.time()
mref = fit(np.vstack([X, X]), np.concatenate([Y[:, 0], Y[:, 1]]))
R = np.zeros(243, int); _, _, rev_ref, L_ref = evaluate(mref)
print(f'{SOLV}: floor={floor:.3f}  ref reversal={rev_ref}  ref L*={L_ref:.3f}')
designs = {'OFAT': [gi[p] for p in ofat()], 'FCCD-half': [gi[p] for p in fccd(half=True)],
           'BBD': [gi[p] for p in bbd()], 'FCCD': [gi[p] for p in fccd()]}
for s in range(NSEED):
    rng = np.random.default_rng(1000 + s); R = rng.integers(0, 2, 243)
    for name, idx in designs.items():
        idx = np.asarray(idx); rows.append((name, len(idx), s, *evaluate(fit(X[idx], Y[idx, R[idx]]))))
    perm = rng.permutation(243)
    for n in [11, 15, 21, 27, 41, 60, 100, 243]:
        idx = perm[:n]; rows.append(('Random', n, s, *evaluate(fit(X[idx], Y[idx, R[idx]]))))
    idx = list(perm[:10]); y = [Y[j, R[j]] for j in idx]
    while len(idx) < 100:
        m = fit(X[idx], np.array(y)); sd = m.predict(X, return_std=True)[1]; sd[idx] = -1
        j = int(np.argmax(sd)); idx.append(j); y.append(Y[j, R[j]])
        if len(idx) in (27, 41, 60, 100):
            rows.append(('AL-unc', len(idx), s, *evaluate(fit(X[idx], np.array(y)))))
    print(f'seed {s} done ({time.time()-t0:.0f}s)', flush=True)
r = pd.DataFrame(rows, columns=['strategy', 'n', 'seed', 'rmse', 'rmse_ho', 'rev', 'Lstar'])
r['Lerr'] = (r.Lstar - L_ref).abs()
r.to_csv(f'../results/pilot_{SOLV.replace("/", "-")}.csv', index=False)
print(r.groupby(['strategy', 'n']).agg(rmse_med=('rmse', 'median'), p_rev=('rev', 'mean'),
                                        p_L005=('Lerr', lambda v: np.mean(v <= 0.05))).round(3).to_string())
