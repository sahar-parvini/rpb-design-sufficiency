"""Table S1 (MDEA24/PZ6 rows) — replay of the crossover loading L* for MDEA24/PZ6 (100 seeds). Run from code/.
Writes ../results/replay_mdea_L.csv and prints the fraction of seeds within each tolerance of the reference L*."""
import os, json, time, numpy as np, pandas as pd
import p2lib as L
os.makedirs('../results', exist_ok=True)
dopt = json.load(open('../results/dopt.json'))          # written by run_full.py
P = L.Problem('MDEA24/PZ6', 'eta'); gi = P.gi


def Lonly(m):
    pr = lambda Z: np.clip(m.predict(Z), 0, 100); return L.lstar(*L.delta_T(pr))


des = {'FCCD-half': [gi[p] for p in L.fccd(half=True)], 'BBD': [gi[p] for p in L.bbd()], 'FCCD': [gi[p] for p in L.fccd()],
       'Dopt-60': dopt['60'], 'Dopt-41': dopt['41']}
rows = []; t0 = time.time()
for s in range(100):
    rng = np.random.default_rng(1000 + s); R = rng.integers(0, 2, 243); perm = rng.permutation(243)
    for nm, idx in des.items(): rows.append(dict(strategy=nm, n=len(idx), seed=s, Lstar=Lonly(L.fit(*P.train(idx, R)))))
    for n in [41, 50, 60, 80, 100, 150, 243]: rows.append(dict(strategy='Random', n=n, seed=s, Lstar=Lonly(L.fit(*P.train(perm[:n], R)))))
    if s % 20 == 19: print(s, '%.0fs' % (time.time() - t0), flush=True)
df = pd.DataFrame(rows); df.to_csv('../results/replay_mdea_L.csv', index=False)
for ref, lab in ((0.118, 'GPR ref 0.118'), (0.082, 'data interp 0.082')):
    for tol in (0.03, 0.05, 0.10):
        g = df.assign(ok=(df.Lstar - ref).abs() <= tol).groupby(['strategy', 'n']).ok.mean().round(2)
        print(lab, 'tol', tol, g.to_dict())
