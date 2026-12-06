"""Pass rates of the fixed designs for the ln KGa accuracy criterion (Table S1), from the same replay settings."""
import numpy as np, pandas as pd, warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from common import *
warnings.filterwarnings('ignore')
d = load(); rows = []
for sv in ['MEA30', 'MEA24/PZ6', 'MEA18/PZ12', 'MDEA24/PZ6']:
    X, Y, yref = solvent_arrays(d, sv, 'lnkga'); gi = grid_index(X); v = ~np.isnan(Y).any(1)
    D = {'OFAT': [gi[p] for p in ofat()], 'FCCD-half': [gi[p] for p in fccd(half=True)], 'BBD': [gi[p] for p in bbd()], 'FCCD': [gi[p] for p in fccd()]}
    def rm(idx, R):
        idx = np.asarray(idx); y = Y[idx, R[idx]]; ok = ~np.isnan(y)
        k = C(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
        m = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(X[idx[ok]], y[ok])
        p = m.predict(X); return np.sqrt(np.mean((p[v] - yref[v]) ** 2))
    for s in range(100):
        R = np.random.default_rng(1000 + s).integers(0, 2, 243)
        full = rm(np.arange(243), R)
        for k, idx in D.items():
            rows.append(dict(solvent=sv, strategy=k, seed=s, ok=rm(idx, R) <= 1.10 * full))
P = pd.DataFrame(rows).groupby(['strategy', 'solvent']).ok.mean(); P.to_csv('../results/lnkga_fixed_pass.csv'); print(P)
