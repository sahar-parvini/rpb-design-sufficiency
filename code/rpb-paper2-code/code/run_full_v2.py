"""Full retrospective benchmark for one response and one absorbent over a seed range (Figs. 6-7, Table 9).
Usage (from code/): python run_full.py <resp: eta|lnkga> <absorbent> <seed_from> <seed_to>
Appends rows to ../results/<resp>_<absorbent>.csv
"""
import sys, os, time, warnings, itertools, json
import numpy as np, pandas as pd
from scipy.stats import kendalltau
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from common import *

warnings.filterwarnings('ignore')
RESP, SOLV, S0, S1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs('../results', exist_ok=True)
OUT = f'../results/v2_{RESP}_{SOLV.replace("/", "-")}.csv'
d = load()
X, Y, yref = solvent_arrays(d, SOLV, RESP)
gi = grid_index(X)
valid_eval = ~np.isnan(Y).any(axis=1)          # conditions with both replicates (ln KGa: 24 excluded overall)
lo, hi = (0, 100) if RESP == 'eta' else (-np.inf, np.inf)
sig_e = np.sqrt(np.nanmean((Y[:, 0] - Y[:, 1]) ** 2) / 2)

BASE = np.array(list(itertools.product([-1, 0, 1], repeat=3)), float)   # (G, Lq, N) combos

# ---- reference targets (efficiency only) ----
if RESP == 'eta':
    ym = yref.copy()
    ref_rank = [np.ptp([ym[X[:, j] == v].mean() for v in (-1, 0, 1)]) for j in range(5)]

    def combo_dT(pred_on, l):
        Xh = np.column_stack([np.full(27, l), BASE, np.ones(27)]); Xl = Xh.copy(); Xl[:, 4] = -1
        return pred_on(Xh) - pred_on(Xl)
    lookup = lambda Z: np.array([yref[gi[tuple(r.astype(int))]] for r in Z])
    ref_c = {l: combo_dT(lookup, l) for l in (-1, 1)}
    amb = {l: np.abs(ref_c[l]) < 2 * sig_e for l in (-1, 1)}


def fit(Xt, yt, kernel=None):
    if kernel is None:
        k = C(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
        m = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0)
    else:
        m = GaussianProcessRegressor(kernel, normalize_y=True, optimizer=None)
    return m.fit(Xt, yt)


def evaluate(m, R, idx):
    pr = lambda Z: np.clip(m.predict(Z), lo, hi)
    p = pr(X)
    v = valid_eval
    rmse = np.sqrt(np.mean((p[v] - yref[v]) ** 2))
    yho = Y[np.arange(243), 1 - R]
    vh = ~np.isnan(yho)
    rmse_ho = np.sqrt(np.mean((p[vh] - yho[vh]) ** 2))
    un = np.ones(243, bool); un[np.asarray(idx)] = False
    rmse_unsel = np.sqrt(np.mean((p[v & un] - yref[v & un]) ** 2))
    rmse_ho_unsel = np.sqrt(np.mean((p[vh & un] - yho[vh & un]) ** 2))
    res = dict(rmse=rmse, rmse_ho=rmse_ho, rmse_unsel=rmse_unsel, rmse_ho_unsel=rmse_ho_unsel, mean_pred=p.mean())
    if RESP == 'eta':
        Lc, dT = delta_T(pr)
        res['rev'] = bool(dT[0] > 0 and dT[-1] < 0)
        res['Lstar'] = lstar(Lc, dT)
        ok = []
        for l in (-1, 1):
            c = combo_dT(pr, l)
            ok.append((np.sign(c) == np.sign(ref_c[l]))[~amb[l]])
        res['rev_combo'] = float(np.mean(np.concatenate(ok)))
        res['rev_lo'] = float(np.mean(ok[0])); res['rev_hi'] = float(np.mean(ok[1]))
        res['n_lo'] = len(ok[0]); res['n_hi'] = len(ok[1])
        res['dT_lo'] = float(dT[0]); res['dT_hi'] = float(dT[-1])
        rank = [np.ptp([p[X[:, j] == lv].mean() for lv in (-1, 0, 1)]) for j in range(5)]
        res['tau'] = kendalltau(rank, ref_rank)[0]
        res['top3'] = bool(list(np.argsort(rank)[::-1][:3]) == list(np.argsort(ref_rank)[::-1][:3]))
    return res


def train(idx, R):
    idx = np.asarray(idx); y = Y[idx, R[idx]]; ok = ~np.isnan(y)
    return X[idx[ok]], y[ok]


# ---- fixed designs ----
designs = {'OFAT': [gi[p] for p in ofat()], 'FCCD-half': [gi[p] for p in fccd(half=True)],
           'BBD': [gi[p] for p in bbd()], 'FCCD': [gi[p] for p in fccd()]}
dfile = '../results/dopt.json'
if os.path.exists(dfile):
    dopt = json.load(open(dfile))
else:
    dopt = {str(n): [int(i) for i in d_optimal(X, n, np.random.default_rng(7), n_start=10)] for n in (21, 27, 41, 60)}
    json.dump(dopt, open(dfile, 'w'))
for n, idx in dopt.items():
    designs[f'Dopt-{n}'] = idx
RAND_B = [11, 13, 15, 18, 21, 24, 27, 30, 35, 41, 50, 60, 80, 100, 150, 243]
AL_REC = set([15, 18, 21, 24, 27, 30, 35, 41, 50, 60, 80, 100, 150])
AL_MAX = 150

t0 = time.time(); rows = []
for s in range(S0, S1):
    rng = np.random.default_rng(1000 + s)
    R = rng.integers(0, 2, 243)
    perm = rng.permutation(243)
    for name, idx in designs.items():
        rows.append(dict(strategy=name.split('-')[0] if name.startswith('Dopt') else name, n=len(idx), seed=s,
                         **evaluate(fit(*train(idx, R)), R, idx)))
    for n in RAND_B:
        rows.append(dict(strategy='Random', n=n, seed=s, **evaluate(fit(*train(perm[:n], R)), R, perm[:n])))
    for start, idx0 in (('AL-rand10', list(perm[:10])), ('AL-FCCDhalf', list(designs['FCCD-half']))):
        idx = list(idx0); kern = None
        while len(idx) < AL_MAX:
            Xt, yt = train(idx, R)
            if kern is None or len(idx) % 10 == 0:
                m = fit(Xt, yt); kern = m.kernel_
            else:
                m = fit(Xt, yt, kern)
            sd = m.predict(X, return_std=True)[1]; sd[idx] = -1
            idx.append(int(np.argmax(sd)))
            if len(idx) in AL_REC and len(idx) > len(idx0):
                rows.append(dict(strategy=start, n=len(idx), seed=s, **evaluate(fit(*train(idx, R)), R, idx)))
    print(f'{RESP} {SOLV} seed {s} ({time.time()-t0:.0f}s)', flush=True)

df = pd.DataFrame(rows)
df['solvent'] = SOLV
df.to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
