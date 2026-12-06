"""Revised Figs. 4 and 9 (v11): training runs marked."""
"""Paper 2 v8 — new process-analysis figures: parity, residuals, SHAP, response surfaces, biomethane window maps.
Run from the code/ folder: python figs_new.py
"""
import os, sys, json, warnings, itertools, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import p2lib as L
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
OUT = '../results'; os.makedirs(OUT, exist_ok=True); os.makedirs('../figures', exist_ok=True)
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
                     'legend.frameon': False, 'axes.titlelocation': 'left'})
COL = {'MEA30': '#2a6fdb', 'MEA24/PZ6': '#e8590c', 'MEA18/PZ12': '#2b8a3e', 'MDEA24/PZ6': '#ae3ec9'}
MK = {'MEA30': 'o', 'MEA24/PZ6': 's', 'MEA18/PZ12': '^', 'MDEA24/PZ6': 'D'}
MODELS = ['GPR', 'ANN', 'XGBoost', 'RSM', 'RF']
LET = 'abcdefgh'
Lg = np.linspace(-1, 1, 41); Tg = np.linspace(-1, 1, 41); LL, TT = np.meshgrid(Lg, Tg)
Zq = np.column_stack([LL.ravel(), np.zeros(LL.size), np.zeros(LL.size), np.zeros(LL.size), TT.ravel()])
cols = ['Full factorial, 243 runs', 'Half-FCCD, 27 runs', 'BBD, 41 runs', 'OFAT, 11 runs']
fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True, sharey=True)
levels = np.arange(0, 101, 5)
for r, sv in enumerate(['MEA30', 'MDEA24/PZ6']):
    X, Y, ym = L.solvent_arrays(sv, 'eta'); gi = {tuple(p.astype(int)): i for i, p in enumerate(X)}
    R = np.random.default_rng(1000).integers(0, 2, 243)
    ids = {cols[0]: np.arange(243), cols[1]: [gi[p] for p in L.fccd(half=True)], cols[2]: [gi[p] for p in L.bbd()], cols[3]: [gi[p] for p in L.ofat()]}
    for c, (dn, idx) in enumerate(ids.items()):
        idx = np.array(idx); m = L.fit(X[idx], Y[idx, R[idx]]); Zp = np.clip(m.predict(Zq), 0, 100).reshape(LL.shape)
        ax = axs[r, c]; cs = ax.contourf(0.2 + 0.2 * LL, 50 + 10 * TT, Zp, levels=levels, cmap='viridis', vmin=0, vmax=100)
        cl = ax.contour(0.2 + 0.2 * LL, 50 + 10 * TT, Zp, levels=np.arange(10, 100, 10), colors='white', linewidths=0.4)
        ax.clabel(cl, fontsize=5.5, fmt='%d')
        mid = (X[:, 1] == 0) & (X[:, 2] == 0) & (X[:, 3] == 0)
        ax.scatter(0.2 + 0.2 * X[mid, 0], 50 + 10 * X[mid, 4], s=16, facecolor='none', edgecolor='white', lw=0.9, clip_on=False, zorder=4)
        tr_mid = np.zeros(243, bool); tr_mid[idx] = True; tr_mid &= mid
        ax.scatter(0.2 + 0.2 * X[tr_mid, 0], 50 + 10 * X[tr_mid, 4], s=18, facecolor='#111111', edgecolor='white', lw=0.7, clip_on=False, zorder=6)
        if r == 0: ax.set_title(dn, fontsize=7.5)
        if c == 0: ax.set_ylabel(f'{sv}\nTemperature (°C)')
        ax.text(0.04, 0.96, LET[r * 4 + c], transform=ax.transAxes, fontweight='bold', fontsize=9, color='white', va='top')
fig.supxlabel('Lean loading (mol mol$^{-1}$)', fontsize=8, y=0.0)
cb = fig.colorbar(cs, ax=axs, shrink=0.8, pad=0.02); cb.set_label('Predicted η (%)')
fig.savefig(f'../figures/Fig_surfaces.pdf'); fig.savefig(f'../figures/Fig_surfaces.png'); plt.close(fig)

# ---------- biomethane window maps (purity) ----------
THR, BAND = 97.5, 0.6
def mosaic_idx(x):
    x = x.astype(int) + 1; return x[0] * 3 + x[4], x[1] * 9 + x[2] * 3 + x[3]
cmap = ListedColormap(['#eef0f3', '#2b8a3e', '#f59f00', '#e03131'])  # TN, TP, FN, FP
fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.1), gridspec_kw=dict(hspace=0.45))
summary = []
for c, sv in enumerate(L.SOLVS):
    X, Y, ym = L.solvent_arrays(sv, 'pur'); gi = {tuple(p.astype(int)): i for i, p in enumerate(X)}
    truth = ym >= THR; band = np.abs(ym - THR) < BAND
    rng = np.random.default_rng(1000); R = rng.integers(0, 2, 243); perm = rng.permutation(243)
    tr = lambda idx: (X[np.asarray(idx)], Y[np.asarray(idx), R[np.asarray(idx)]])
    half = [gi[p] for p in L.fccd(half=True)]
    idx = list(perm[:10]); kern = None
    while len(idx) < 27:
        Xt, yt = tr(idx)
        if kern is None or len(idx) % 10 == 0: mm = L.fit(Xt, yt); kern = mm.kernel_
        else: mm = L.fit(Xt, yt, kern)
        mu, sd = mm.predict(X, return_std=True); a = 1.96 * sd - np.abs(mu - THR); a[idx] = -np.inf; idx.append(int(np.argmax(a)))
    for r, (lab, sel) in enumerate((('Level-set AL (27)', idx), ('Half-fraction FCCD (27)', half))):
        m = L.fit(*tr(sel)); pred = np.clip(m.predict(X), 0, 100) >= THR
        M = np.zeros((9, 27))
        for i in range(243):
            rr, cc = mosaic_idx(X[i]); M[rr, cc] = 1 if (truth[i] and pred[i]) else 2 if (truth[i] and not pred[i]) else 3 if (pred[i] and not truth[i]) else 0
        ax = axs[r, c]; ax.imshow(M, cmap=cmap, vmin=0, vmax=3, aspect='auto', interpolation='nearest')
        for i in np.where(band)[0]:
            rr, cc = mosaic_idx(X[i]); ax.plot(cc, rr, '.', ms=1.8, color='#1f2933')
        for i in sel:
            rr, cc = mosaic_idx(X[i]); ax.plot(cc, rr, marker='s', ms=3.2, mfc='none', mec='#1f2933', mew=0.6)
        for k in (3, 6): ax.axhline(k - 0.5, color='white', lw=0.8)
        for k in (9, 18): ax.axvline(k - 0.5, color='white', lw=0.8)
        ax.set_xticks([]); ax.set_yticks([1, 4, 7] if c == 0 else []); ax.set_yticklabels(['L = 0', 'L = 0.2', 'L = 0.4'] if c == 0 else [])
        for sp in ax.spines.values(): sp.set_visible(False)
        clear = ~band; bacc = np.mean([np.mean(pred[clear & truth]) if (clear & truth).any() else np.nan, np.mean(~pred[clear & ~truth])])
        ax.set_title((f'{sv}\n' if r == 0 else '') + f'balanced accuracy {bacc:.2f}', fontsize=7)
        if r == 1: ax.set_xlabel('G: 15 | 25 | 35 m$^3$ h$^{-1}$ (blocks);\nQ$_L$ × N within each block', fontsize=6)
        if c == 0: ax.set_ylabel(lab, fontsize=7)
        summary.append(dict(solvent=sv, strategy=lab, window=int(truth.sum()), TP=int((truth & pred).sum()), FN=int((truth & ~pred).sum()), FP=int((~truth & pred).sum()), BA_clear=bacc))
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color='#2b8a3e', label='window, found'), Patch(color='#f59f00', label='window, missed'), Patch(color='#e03131', label='false alarm'), Patch(color='#eef0f3', label='outside window'), plt.Line2D([], [], ls='', marker='s', mfc='none', mec='#1f2933', ms=4, label='measured (training) run'), plt.Line2D([], [], ls='', marker='.', color='#1f2933', ms=4, label='within ±0.6 mol% of limit')],
           loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.2), fontsize=7, handlelength=1)
fig.savefig(f'../figures/Fig_window_map.pdf'); fig.savefig(f'../figures/Fig_window_map.png'); plt.close(fig)

pd.DataFrame(summary).to_csv(f'{OUT}/window_map_summary.csv', index=False)
print(pd.DataFrame(summary).round(3).to_string())
