"""Revision analyses (v11) from the v2 replay outputs: per-absorbent pass rates, runs required,
three error definitions (Fig. S6) and biomethane-window scoring variants (Table S4).
Run from code/ after run_full_v2.py (eta) and run_levelset_v2.py for the four absorbents."""
import glob, warnings
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from common import *

warnings.filterwarnings('ignore')
SOLVS = ['MEA30', 'MEA24/PZ6', 'MEA18/PZ12', 'MDEA24/PZ6']
d = load()
Lref, floor = {}, {}
for s in SOLVS:
    X, Y, yref = solvent_arrays(d, s, 'eta')
    k = C(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
    m = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(np.vstack([X, X]), np.r_[Y[:, 0], Y[:, 1]])
    Lref[s] = lstar(*delta_T(lambda Z: np.clip(m.predict(Z), 0, 100)))
    floor[s] = np.sqrt(np.nanmean((Y[:, 0] - Y[:, 1]) ** 2) / 2) / np.sqrt(2)
cv = pd.read_csv('../results/cv_metrics.csv'); cv = cv[(cv.resp == 'eta') & (cv.model == 'GPR')].set_index('solvent').RMSE

E = pd.concat([pd.read_csv(f) for f in glob.glob('../results/v2_eta_*.csv') if 'all_scored' not in f])
E['Lerr'] = (E.Lstar - E.solvent.map(Lref)).abs()
asym = E[(E.strategy == 'Random') & (E.n == 243)].groupby('solvent').rmse.median()
E['acc_ok'] = E.rmse <= 1.10 * E.solvent.map(asym)
E['acc2_ok'] = E.rmse <= 2.0 * E.solvent.map(asym)
E['acc15_ok'] = E.rmse <= 1.5 * E.solvent.map(asym)
E['oos_ok'] = E.rmse_unsel <= 1.10 * E.solvent.map(cv)          # unselected conditions vs dense-data CV error
E['oos2_ok'] = E.rmse_unsel <= 1.5 * E.solvent.map(cv)
E['rev_ok'] = E.rev.astype(bool)
E['Lstar_ok'] = E.Lerr <= 0.05
E['combo_ok'] = E.rev_combo >= 0.9
E['lo_ok'] = E.rev_lo >= 0.9; E['hi_ok'] = E.rev_hi >= 0.9; E['both_ok'] = E.lo_ok & E.hi_ok
E['rank_ok'] = (E.tau >= 0.8 - 1e-9) & E.top3.astype(bool)
order_ref = ['MEA18/PZ12', 'MEA24/PZ6', 'MEA30', 'MDEA24/PZ6']
pv = E.pivot_table(index=['strategy', 'n', 'seed'], columns='solvent', values='mean_pred')
pv['solv_ok'] = pv[order_ref].apply(lambda r: list(r.sort_values(ascending=False).index) == order_ref, axis=1)
E = E.merge(pv['solv_ok'].reset_index(), on=['strategy', 'n', 'seed'], how='left')
E['solvent_floor'] = E.solvent.map(floor)


def runs_needed(g, col, q=0.9):
    p = g.groupby('n')[col].mean().sort_index(); ns = list(p.index)
    for i, n in enumerate(ns):
        if (p.iloc[i:] >= q).all():
            return n
    return np.nan


crit = ['acc_ok', 'acc15_ok', 'acc2_ok', 'oos_ok', 'oos2_ok', 'rev_ok', 'combo_ok', 'lo_ok', 'hi_ok', 'both_ok', 'Lstar_ok', 'rank_ok', 'solv_ok']
T = pd.DataFrame([dict(solvent=s, strategy=st, **{c: runs_needed(g[g.n < 243] if c.startswith('oos') else g, c) for c in crit}) for (s, st), g in E.groupby(['solvent', 'strategy'])])
T.to_csv('../results/v2_runs_needed.csv', index=False)
fixed = E[E.strategy.isin(['OFAT', 'FCCD-half', 'BBD', 'FCCD'])]
P = fixed.groupby(['strategy', 'solvent'])[crit].mean().round(2)
P.to_csv('../results/v2_fixed_pass_rates.csv')
pd.set_option('display.width', 250)
print('Lref', {k: round(v, 3) for k, v in Lref.items()}, '\nasym', asym.round(3).to_dict(), '\ncv', cv.round(2).to_dict())
print('\nRuns needed'); print(T.to_string(index=False))
print('\nFixed-design pass rates'); print(P.to_string())
# three error definitions
E['r_all'] = E.rmse / E.solvent_floor; E['r_un'] = E.rmse_unsel / E.solvent_floor; E['r_ho'] = E.rmse_ho / E.solvent_floor
Q = E.groupby(['strategy', 'n'])[['r_all', 'r_un', 'r_ho']].median().round(2)
Q.to_csv('../results/v2_error_definitions.csv')
print('\nMedian RMSE/floor, all 243 / unselected / unused replicate'); print(Q.loc[['Random', 'AL-rand10', 'FCCD-half', 'BBD', 'FCCD', 'OFAT']].to_string())
print('\nCV RMSE / floor:', (cv / pd.Series(floor)).round(2).to_dict())
E.to_csv('../results/v2_eta_all_scored.csv', index=False)

# biomethane window
Ls = pd.concat([pd.read_csv(f) for f in glob.glob('../results/v2_ls_*.csv')])
for c, col in (('ok', 'bacc'), ('ok_all', 'bacc_all'), ('ok_unq', 'bacc_unq')):
    Ls[c] = Ls[col] >= 0.95
W = pd.DataFrame([dict(solvent=s, strategy=st, **{c: runs_needed(g[g.n < 243] if c == 'ok_unq' else g, c) for c in ('ok', 'ok_all', 'ok_unq')})
                  for (s, st), g in Ls.groupby(['solvent', 'strategy'])])
W.to_csv('../results/v2_window_runs_needed.csv', index=False)
print('\nWindow runs needed (band excluded / all conditions / unqueried only)'); print(W.to_string(index=False))
D = Ls[Ls.n.isin([27, 41]) & Ls.strategy.isin(['LS-rand10', 'LS-FCCDhalf', 'FCCD-half', 'BBD', 'FCCD', 'Random', 'AL-unc'])]
D = D.groupby(['solvent', 'strategy', 'n']).agg(pass_rate=('ok', 'mean'), ba=('bacc', 'median'), ba_all=('bacc_all', 'median'),
                                               ba_unq=('bacc_unq', 'median'), sens=('sens', 'median'), spec=('spec', 'median'),
                                               tp=('tp', 'median'), fn=('fn', 'median'), fp=('fp', 'median'),
                                               in_window=('n_in_window', 'median')).round(3)
D.to_csv('../results/v2_window_details.csv'); print(D.to_string())
