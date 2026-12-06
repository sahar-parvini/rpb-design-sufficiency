"""Summaries of the common held-out test set (run_holdout.py): Table S6 (efficiency) and Table S4 (window)."""
import glob, numpy as np, pandas as pd
S = ['MEA30', 'MEA24/PZ6', 'MEA18/PZ12', 'MDEA24/PZ6']


def runs_needed(p):
    p = p.sort_index(); ns = list(p.index)
    for i, n in enumerate(ns):
        if (p.iloc[i:] >= 0.9).all():
            return n
    return np.nan


# ---- efficiency ----
A = pd.concat([pd.read_csv(f) for f in [f for f in glob.glob('../results/ho_eta_*.csv') if 'summary' not in f]])
ref = A[A.strategy == 'Pool-all'].set_index(['solvent', 'seed']).rmse_test
A['ratio'] = A.rmse_test / [ref[(s, d)] for s, d in zip(A.solvent, A.seed)]
rows = []
for s in S:
    a = A[A.solvent == s]
    r = dict(solvent=s, ref_med=a[a.strategy == 'Pool-all'].rmse_test.median())
    for st in ('AL-unc', 'Random'):
        g = a[a.strategy == st]
        for thr in (1.10, 1.25, 1.5):
            r[f'{st}_{thr}'] = runs_needed((g.ratio <= thr).groupby(g.n).mean())
        r[f'{st}_rmse150'] = g[g.n == 150].rmse_test.median()
    p = a[a.strategy.isin(['Random', 'AL-unc'])].pivot_table(index=['seed', 'n'], columns='strategy', values='rmse_test').dropna()
    dif = (p['AL-unc'] - p['Random'])
    for n in (27, 41, 60, 100, 150):
        dn = dif.xs(n, level='n'); r[f'd{n}'] = dn.median(); r[f'w{n}'] = (dn < 0).mean()
    for st in ('FCCD-half', 'BBD', 'FCCD', 'OFAT'):
        g = a[a.strategy == st]; r[f'{st}_n'] = g.n.median(); r[f'{st}_ratio'] = g.ratio.median()
    rows.append(r)
E = pd.DataFrame(rows); E.to_csv('../results/ho_eta_summary.csv', index=False)
pd.set_option('display.width', 250); print(E.round(2).T.to_string())

# ---- window ----
B = pd.concat([pd.read_csv(f) for f in [f for f in glob.glob('../results/ho_pur_*.csv') if 'summary' not in f]])
B.loc[B.strategy.isin(['OFAT', 'FCCD-half', 'BBD', 'FCCD', 'Pool-all']), 'n'] = 0
rows = []
for (s, st, n), g in B.groupby(['solvent', 'strategy', 'n']):
    tp, fn, fp, tn = g.tp.sum(), g.fn.sum(), g.fp.sum(), g.tn.sum()
    rows.append(dict(solvent=s, strategy=st, n=n, sens=tp / (tp + fn), spec=tn / (tn + fp), ba=0.5 * (tp / (tp + fn) + tn / (tn + fp)),
                     fp_per_seed=fp / g.seed.nunique(), fn_per_seed=fn / g.seed.nunique(), pos_test=g.n_pos_test.iloc[0],
                     win_pool=g.win_pool.iloc[0], discovered=(g.win_queried / g.win_pool).median(),
                     all_found=(g.win_queried == g.win_pool).mean()))
W = pd.DataFrame(rows); W.to_csv('../results/ho_pur_summary.csv', index=False)
print(W[W.strategy.isin(['LS', 'Random', 'AL-unc', 'FCCD-half', 'FCCD', 'BBD', 'Pool-all']) & W.n.isin([0, 21, 27, 41, 60, 100])].round(3).to_string())
