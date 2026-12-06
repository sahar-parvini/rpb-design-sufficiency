"""Apply the pre-specified criteria (Table 7) and build the 'runs required' table (Table 9).
Run after run_full.py for all absorbents and both responses. Writes ../results/eta_all_scored.csv (input of figs_benchmark.py).
"""
import glob, warnings
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from common import *

warnings.filterwarnings('ignore')
SOLVS = ['MEA30', 'MEA24/PZ6', 'MEA18/PZ12', 'MDEA24/PZ6']
d = load()

# reference L* from GPR on all 486 runs of each absorbent
Lref, floor = {}, {}
for s in SOLVS:
    X, Y, yref = solvent_arrays(d, s, 'eta')
    k = C(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
    m = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(np.vstack([X, X]), np.r_[Y[:, 0], Y[:, 1]])
    Lref[s] = lstar(*delta_T(lambda Z: np.clip(m.predict(Z), 0, 100)))
for resp in ('eta', 'lnkga'):
    for s in SOLVS:
        X, Y, _ = solvent_arrays(d, s, resp)
        floor[(resp, s)] = np.sqrt(np.nanmean((Y[:, 0] - Y[:, 1]) ** 2) / 2) / np.sqrt(2)
print('L* ref:', {k: round(v, 3) for k, v in Lref.items()})

E = pd.concat([pd.read_csv(f) for f in glob.glob('../results/eta_*.csv') if 'scored' not in f and 'summary' not in f])
K = pd.concat([pd.read_csv(f) for f in glob.glob('../results/lnkga_*.csv') if 'summary' not in f])
E['Lerr'] = (E.Lstar - E.solvent.map(Lref)).abs()

for R, resp in ((E, 'eta'), (K, 'lnkga')):
    asym = R[(R.strategy == 'Random') & (R.n == 243)].groupby('solvent').rmse.median()
    R['acc_ok'] = R.rmse <= 1.10 * R.solvent.map(asym)
    R['floor'] = R.solvent.map(lambda s: floor[(resp, s)])
    print(f'\n[{resp}] asymptote (median RMSE, random 243) vs floor sigma_e/sqrt2:')
    for s in SOLVS:
        print(f'  {s:11s} asym {asym[s]:.4f}  floor {floor[(resp, s)]:.4f}  ratio {asym[s] / floor[(resp, s)]:.3f}')

E['rev_ok'] = E.rev.astype(bool)
E['Lstar_ok'] = E.Lerr <= 0.05
E['combo_ok'] = E.rev_combo >= 0.9
E['rank_ok'] = (E.tau >= 0.8 - 1e-9) & E.top3.astype(bool)
# absorbent ranking: same strategy, n, seed across the 4 absorbents
order_ref = ['MEA18/PZ12', 'MEA24/PZ6', 'MEA30', 'MDEA24/PZ6']
pv = E.pivot_table(index=['strategy', 'n', 'seed'], columns='solvent', values='mean_pred')
pv['solv_ok'] = pv[order_ref].apply(lambda r: list(r.sort_values(ascending=False).index) == order_ref, axis=1)
E = E.merge(pv['solv_ok'].reset_index(), on=['strategy', 'n', 'seed'], how='left')


def runs_needed(g, col, q=0.9):
    """smallest n from which the pass fraction stays >= q for all larger n of that strategy."""
    p = g.groupby('n')[col].mean().sort_index()
    ns = list(p.index)
    for i, n in enumerate(ns):
        if (p.iloc[i:] >= q).all():
            return n
    return np.nan


crit_E = ['acc_ok', 'rev_ok', 'combo_ok', 'Lstar_ok', 'rank_ok', 'solv_ok']
rows = []
for (s, st), g in E.groupby(['solvent', 'strategy']):
    rows.append(dict(resp='eta', solvent=s, strategy=st, **{c: runs_needed(g, c) for c in crit_E}))
for (s, st), g in K.groupby(['solvent', 'strategy']):
    rows.append(dict(resp='lnkga', solvent=s, strategy=st, acc_ok=runs_needed(g, 'acc_ok')))
T = pd.DataFrame(rows)
T.to_csv('../results/runs_needed.csv', index=False)
pd.set_option('display.width', 200)
print('\nRuns needed (>=90% of seeds; fixed designs: n if passed else NaN)')
print(T.to_string(index=False))

S = E.groupby(['solvent', 'strategy', 'n']).agg(rmse_med=('rmse', 'median'), q25=('rmse', lambda v: v.quantile(.25)),
                                                q75=('rmse', lambda v: v.quantile(.75)), p_rev=('rev_ok', 'mean'),
                                                p_combo=('combo_ok', 'mean'), p_L=('Lstar_ok', 'mean'),
                                                p_rank=('rank_ok', 'mean'), p_solv=('solv_ok', 'mean')).round(3)
S.to_csv('../results/eta_summary.csv')
SK = K.groupby(['solvent', 'strategy', 'n']).agg(rmse_med=('rmse', 'median'), q25=('rmse', lambda v: v.quantile(.25)),
                                                 q75=('rmse', lambda v: v.quantile(.75))).round(4)
SK.to_csv('../results/lnkga_summary.csv')
E.to_csv('../results/eta_all_scored.csv', index=False)
