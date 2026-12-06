"""Leakage check (ranking with held-out replicate) and post hoc threshold sensitivity; Table 3 (English)."""
import numpy as np, pandas as pd, glob
from scipy.stats import spearmanr
E = pd.read_csv('results/eta_all_scored.csv')
# 1) leakage: strategy ranking at matched budgets with rmse vs rmse_ho
for n_set in ([27], [41, 43]):
    g = E[E.n.isin(n_set)].groupby(['solvent', 'strategy'])[['rmse', 'rmse_ho']].median()
    for s, gg in g.groupby(level=0):
        print('leak', n_set, s, 'Spearman', round(spearmanr(gg.rmse, gg.rmse_ho)[0], 3), 'k =', len(gg))
# 2) sensitivity
asym = E[(E.strategy == 'Random') & (E.n == 243)].groupby('solvent').rmse.median()
def need(g, col, q):
    p = g.groupby('n')[col].mean().sort_index()
    for i, n in enumerate(p.index):
        if (p.iloc[i:] >= q).all(): return n
    return np.nan
rows = []
for f in (1.10, 1.25, 1.5, 2.0):
    E['c'] = E.rmse <= f * E.solvent.map(asym)
    for (s, st), g in E.groupby(['solvent', 'strategy']):
        rows.append(dict(crit=f'acc x{f}', solvent=s, strategy=st, q=0.9, n=need(g, 'c', 0.9)))
for tol in (0.03, 0.05, 0.10):
    E['c'] = (E.Lerr <= tol)
    for (s, st), g in E[E.solvent != 'MDEA24/PZ6'].groupby(['solvent', 'strategy']):
        rows.append(dict(crit=f'L* tol {tol}', solvent=s, strategy=st, q=0.9, n=need(g, 'c', 0.9)))
for q in (0.8, 0.9, 0.95):
    for (s, st), g in E.groupby(['solvent', 'strategy']):
        rows.append(dict(crit='reversal', solvent=s, strategy=st, q=q, n=need(g, 'rev_ok', q)))
S = pd.DataFrame(rows)
T = S.groupby(['crit', 'q', 'strategy']).n.agg(lambda v: f'{v.min():.0f}–{v.max():.0f}' if v.notna().all() else (f'{v.min():.0f}–{v.max():.0f}*' if v.notna().any() else '—')).unstack()
print(T.to_string()); S.to_csv('results/sensitivity.csv', index=False)
