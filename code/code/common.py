"""Shared data loading, design construction and evaluation for Paper 2 (retrospective sampling benchmark).
Used by run_full.py, run_levelset.py, run_extrap.py, run_models.py, summarise.py, rsm_check.py, figs_benchmark.py.
Run every script from the code/ folder.
"""
import itertools
import numpy as np
import pandas as pd

DATA = '../data/RPB_2_runs_EXP_data.xlsx'
FACT = ['L', 'G', 'Lq', 'N', 'T']
LEVELS = {'L': [0.0, 0.2, 0.4], 'G': [15, 25, 35], 'Lq': [0.1, 0.2, 0.3], 'N': [400, 700, 1000], 'T': [40, 50, 60]}
RENAME = {'Lean loading set (mol/mol)': 'L', 'Gas flow set (m3/h)': 'G', 'Solvent flow set (m3/h)': 'Lq',
          'Rotor speed (rpm)': 'N', 'Temperature set (°C)': 'T', 'CO2 removal efficiency (%)': 'eta',
          'KGa (s-1)': 'kga', 'Absorption rate (mmol/s)': 'rate', 'CH4 purity, dry (%)': 'pur'}


def load(path=DATA):
    d = pd.read_excel(path, 'Runs').rename(columns=RENAME)
    for c in ['eta', 'kga', 'rate', 'pur']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    d['lnkga'] = np.log(d['kga'])
    return d


def solvent_arrays(d, solvent, resp):
    """Return coded grid X (243x5, levels -1/0/1), replicate matrix Y (243x2), reference mean y_ref."""
    g = d[d.Solvent == solvent].pivot_table(index=FACT, columns='Run', values=resp, aggfunc='first', dropna=False)
    full = pd.MultiIndex.from_product([LEVELS[f] for f in FACT], names=FACT)
    g = g.reindex(full)
    X = np.array([[LEVELS[f].index(v) - 1 for f, v in zip(FACT, idx)] for idx in g.index], float)
    Y = g[[1, 2]].values.astype(float)
    return X, Y, Y.mean(axis=1)


# ---------- classical designs on the coded 3^5 grid ----------
def grid_index(X):
    return {tuple(r.astype(int)): i for i, r in enumerate(X)}


def bbd(k=5):
    pts = []
    for i, j in itertools.combinations(range(k), 2):
        for a, b in itertools.product([-1, 1], repeat=2):
            p = [0] * k; p[i] = a; p[j] = b; pts.append(tuple(p))
    pts.append(tuple([0] * k))
    return pts  # 40 + 1 centre (only one draw available per grid point)


def fccd(k=5, half=False):
    fac = list(itertools.product([-1, 1], repeat=k))
    if half:  # 2^(5-1), generator E = ABCD (resolution V)
        fac = [p for p in fac if p[4] == p[0] * p[1] * p[2] * p[3]]
    ax = []
    for i in range(k):
        for a in [-1, 1]:
            p = [0] * k; p[i] = a; ax.append(tuple(p))
    return fac + ax + [tuple([0] * k)]


def ofat(k=5):
    pts = [tuple([0] * k)]
    for i in range(k):
        for a in [-1, 1]:
            p = [0] * k; p[i] = a; pts.append(tuple(p))
    return pts  # 11


def quad_terms(X):
    k = X.shape[1]
    cols = [np.ones(len(X))] + [X[:, i] for i in range(k)] + [X[:, i] ** 2 for i in range(k)]
    cols += [X[:, i] * X[:, j] for i, j in itertools.combinations(range(k), 2)]
    return np.column_stack(cols)  # 21 terms


def d_optimal(X, n, rng, n_start=10, model=quad_terms):
    """Fedorov-type exchange on the candidate grid, best of n_start random starts."""
    F = model(X); N = len(X); best, bestdet = None, -np.inf
    for _ in range(n_start):
        S = list(rng.choice(N, n, replace=False))
        improved = True
        while improved:
            improved = False
            cur = np.linalg.slogdet(F[S].T @ F[S] + 1e-9 * np.eye(F.shape[1]))[1]
            for a in range(n):
                for c in range(N):
                    if c in S:
                        continue
                    T = S.copy(); T[a] = c
                    v = np.linalg.slogdet(F[T].T @ F[T] + 1e-9 * np.eye(F.shape[1]))[1]
                    if v > cur + 1e-9:
                        S, cur, improved = T, v, True
        if cur > bestdet:
            best, bestdet = S, cur
    return best


# ---------- mechanistic targets ----------
def delta_T(pred_fn):
    """Delta eta_T(L) = eta(T=+1) - eta(T=-1), averaged over the G, Lq, N grid, on a fine coded loading grid."""
    Lc = np.linspace(-1, 1, 81)
    base = np.array(list(itertools.product([-1, 0, 1], repeat=3)), float)
    out = []
    for l in Lc:
        Xh = np.column_stack([np.full(len(base), l), base, np.ones(len(base))])
        Xl = Xh.copy(); Xl[:, 4] = -1
        out.append(np.mean(pred_fn(Xh) - pred_fn(Xl)))
    return Lc, np.array(out)


def lstar(Lc, dT):
    """First sign change from + to -; returned in mol/mol. NaN if absent."""
    for i in range(len(dT) - 1):
        if dT[i] > 0 >= dT[i + 1]:
            lc = Lc[i] + (0 - dT[i]) * (Lc[i + 1] - Lc[i]) / (dT[i + 1] - dT[i])
            return 0.2 + 0.2 * lc
    return np.nan
