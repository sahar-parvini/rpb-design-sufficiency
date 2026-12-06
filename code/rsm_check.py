"""Robustness: classical designs vs random with their 'natural' model (full quadratic RSM, logit scale as Paper-1 style)."""
import json, numpy as np, pandas as pd
from common import *
d = load('../data/RPB_2_runs_EXP_data.xlsx'); dopt = json.load(open('results/dopt.json'))
lg = lambda p: np.log(np.clip(p, .5, 99.5) / (100 - np.clip(p, .5, 99.5)))
il = lambda z: 100 / (1 + np.exp(-z))
rows = []
for s in ['MEA30', 'MEA24/PZ6', 'MEA18/PZ12', 'MDEA24/PZ6']:
    X, Y, yref = solvent_arrays(d, s, 'eta'); gi = grid_index(X); F = quad_terms(X)
    D = {'FCCD-half': [gi[p] for p in fccd(half=True)], 'BBD': [gi[p] for p in bbd()], 'FCCD': [gi[p] for p in fccd()],
         'Dopt-27': dopt['27'], 'Dopt-41': dopt['41'], 'Dopt-60': dopt['60']}
    for seed in range(100):
        rng = np.random.default_rng(1000 + seed); R = rng.integers(0, 2, 243); perm = rng.permutation(243)
        sets = dict(D); sets.update({f'Random-{n}': perm[:n] for n in (27, 41, 43, 60)})
        for name, idx in sets.items():
            idx = np.asarray(idx); y = Y[idx, R[idx]]
            for scale in ('pp', 'logit'):
                t = y if scale == 'pp' else lg(y)
                b = np.linalg.lstsq(F[idx], t, rcond=None)[0]; p = F @ b
                p = np.clip(p, 0, 100) if scale == 'pp' else il(p)
                rows.append((s, name, len(idx), scale, seed, np.sqrt(np.mean((p - yref) ** 2))))
r = pd.DataFrame(rows, columns=['solvent', 'design', 'n', 'scale', 'seed', 'rmse'])
print(r.groupby(['scale', 'design', 'n', 'solvent']).rmse.median().unstack().round(2).to_string())
r.to_csv('results/rsm_check.csv', index=False)
