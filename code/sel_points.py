"""Store design points chosen by each strategy for one representative seed (MEA30, seed 0) for Fig. 5."""
import json, warnings, numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from common import *
warnings.filterwarnings('ignore')
d = load('../data/RPB_2_runs_EXP_data.xlsx'); S = 'MEA30'
Xe, Ye, _ = solvent_arrays(d, S, 'eta'); Xp, Yp, ypur = solvent_arrays(d, S, 'pur')
gi = grid_index(Xe)
def fit(Xt, yt):
    k = C(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(Xt, yt)
rng = np.random.default_rng(1000); R = rng.integers(0, 2, 243); perm = rng.permutation(243)
out = {'BBD': [gi[p] for p in bbd()], 'FCCD': [gi[p] for p in fccd()]}
for lab, Y, acq in (('AL (uncertainty)', Ye, 'unc'), ('Level-set AL', Yp, 'str')):
    idx = list(perm[:10])
    while len(idx) < 41:
        m = fit(Xe[idx], Y[np.array(idx), R[np.array(idx)]]); mu, sd = m.predict(Xe, return_std=True)
        a = sd if acq == 'unc' else 1.96 * sd - np.abs(mu - 97.5); a[idx] = -np.inf; idx.append(int(np.argmax(a)))
    out[lab] = [int(i) for i in idx]
out['feasible'] = [int(i) for i in np.where(ypur >= 97.5)[0]]
out['X'] = Xe.tolist()
json.dump(out, open('results/sel_points.json', 'w'))
print({k: len(v) for k, v in out.items()})
