import numpy as np, pandas as pd, glob
T = pd.read_csv('results/runs_needed.csv'); T = T[T.resp == 'eta']
L = pd.concat([pd.read_csv(f) for f in glob.glob('results/ls_*.csv')]); L['ok'] = L.bacc >= 0.95
def need(g):
    p = g.groupby('n').ok.mean().sort_index()
    for i, n in enumerate(p.index):
        if (p.iloc[i:] >= 0.9).all(): return n
    return np.nan
W = L.groupby(['solvent', 'strategy']).apply(need).rename('window').reset_index()
W['strategy'] = W.strategy.replace({'AL-unc': 'AL-rand10'})
W = W[~W.strategy.isin(['LS-FCCDhalf'])]
W.loc[W.strategy == 'LS-rand10', 'strategy'] = 'LS'
T = T.merge(W, on=['solvent', 'strategy'], how='outer')
fixedn = {'OFAT': 11, 'FCCD-half': 27, 'BBD': 41, 'FCCD': 43}
def cell(v, st):
    v = v.values; ok = ~np.isnan(v); k = ok.sum()
    if k == 0: return 'not met'
    if st in fixedn: return 'met (4/4)' if k == 4 else f'met ({k}/4)'
    r = f'{np.nanmin(v):.0f}' if np.nanmin(v) == np.nanmax(v) else f'{np.nanmin(v):.0f}–{np.nanmax(v):.0f}'
    return r if k == 4 else r + f' ({k}/4)'
cols = [('acc_ok', 'Accuracy (≤ 1.10 × full-grid RMSE)'), ('rev_ok', 'T-effect reversal (averaged)'),
        ('combo_ok', 'Reversal in ≥ 90% of cells'), ('Lstar_ok', 'L* within ±0.05 mol/mol'),
        ('rank_ok', 'Factor ranking'), ('solv_ok', 'Absorbent ranking'), ('window', 'CH4 ≥ 97.5% window')]
names = {'OFAT': 'OFAT (11)', 'FCCD-half': 'Half-fraction FCCD (27)', 'BBD': 'Box–Behnken (41)', 'FCCD': 'Face-centred CCD (43)',
         'Dopt': 'D-optimal (21–60)', 'Random': 'Random', 'AL-rand10': 'Active learning (GPR uncertainty)',
         'AL-FCCDhalf': 'Active learning, half-FCCD start', 'LS': 'Level-set active learning (straddle)'}
rows = []
for st in ['OFAT', 'FCCD-half', 'BBD', 'FCCD', 'Dopt', 'Random', 'AL-rand10', 'AL-FCCDhalf', 'LS']:
    g = T[T.strategy == st]
    r = {'Strategy': names[st]}
    for c, lab in cols:
        r[lab] = cell(g[c], st) if c in g and g[c].notna().any() or st in fixedn else ('—' if st == 'LS' and c != 'window' else cell(g[c], st))
        if st == 'LS' and c != 'window': r[lab] = 'n/a'
    rows.append(r)
D = pd.DataFrame(rows); D.loc[D.Strategy.str.startswith('Active learning (GPR'), 'CH4 ≥ 97.5% window'] = cell(W[W.strategy == 'AL-rand10'].window, 'x')
md = D.to_markdown(index=False); print(md); open('results/Table3.md', 'w').write(md)
