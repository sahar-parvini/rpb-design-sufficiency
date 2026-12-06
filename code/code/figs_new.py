"""Paper 2 v8 — new process-analysis figures: parity, residuals, SHAP, response surfaces, biomethane window maps.
Run from the code/ folder: python figs_new.py
"""
import os, sys, json, warnings, itertools, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import p2lib as L
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import shap
OUT = '../results'; os.makedirs(OUT, exist_ok=True); os.makedirs('../figures', exist_ok=True)
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
                     'legend.frameon': False, 'axes.titlelocation': 'left'})
COL = {'MEA30': '#2a6fdb', 'MEA24/PZ6': '#e8590c', 'MEA18/PZ12': '#2b8a3e', 'MDEA24/PZ6': '#ae3ec9'}
MK = {'MEA30': 'o', 'MEA24/PZ6': 's', 'MEA18/PZ12': '^', 'MDEA24/PZ6': 'D'}
MODELS = ['GPR', 'ANN', 'XGBoost', 'RSM', 'RF']
LET = 'abcdefgh'
P = pd.read_csv(f'{OUT}/cv_predictions.csv'); T = pd.read_csv(f'{OUT}/cv_metrics.csv')
pool = pd.read_csv(f'{OUT}/cv_metrics_pooled.csv')
sig_e = 1.403  # pooled single-run SD of efficiency (Section 3.3)

# ---------- parity ----------
fig, axs = plt.subplots(1, 5, figsize=(7.2, 1.85), sharex=True, sharey=True)
for ax, m, l in zip(axs, MODELS, LET):
    g = P[(P.resp == 'eta') & (P.model == m)]
    for sv in L.SOLVS:
        h = g[g.solvent == sv]; ax.scatter(h.y, h.yhat, s=4, marker=MK[sv], color=COL[sv], alpha=0.55, lw=0, label=sv)
    ax.plot([0, 100], [0, 100], color='#1f2933', lw=0.8)
    r = pool[(pool.resp == 'eta') & (pool.model == m)].iloc[0]
    ax.text(2, 100, f'{m}\nR² = {r.R2:.3f}\nRMSE = {r.RMSE:.2f}', va='top', fontsize=6.5)
    ax.set_xlim(-3, 103); ax.set_ylim(-3, 103); ax.set_aspect('equal')
    ax.text(-0.12, 1.06, l, transform=ax.transAxes, fontweight='bold', fontsize=9)
axs[0].set_ylabel('Predicted η (%)'); fig.supxlabel('Measured η, replicate mean (%)', fontsize=8, y=0.02)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=4,bbox_to_anchor=(0.5,-0.2),markerscale=2.5)
fig.savefig(f'../figures/Fig_parity.pdf'); fig.savefig(f'../figures/Fig_parity.png'); plt.close(fig)

# ---------- residuals ----------
fig, axs = plt.subplots(1, 5, figsize=(7.2, 1.7), sharex=True, sharey=True)
for ax, m, l in zip(axs, MODELS, LET):
    g = P[(P.resp == 'eta') & (P.model == m)]
    ax.axhspan(-2 * sig_e, 2 * sig_e, color='#e4e7eb', lw=0, zorder=0)
    for sv in L.SOLVS:
        h = g[g.solvent == sv]; ax.scatter(h.yhat, h.yhat - h.y, s=4, marker=MK[sv], color=COL[sv], alpha=0.55, lw=0, label=sv)
    ax.axhline(0, color='#1f2933', lw=0.7); ax.set_title(m); ax.set_ylim(-15, 15); ax.set_xlim(-3, 103)
    ax.text(-0.12, 1.08, l, transform=ax.transAxes, fontweight='bold', fontsize=9)
axs[0].set_ylabel('Residual, predicted − measured\n(percentage points)'); fig.supxlabel('Predicted η (%)', fontsize=8, y=-0.05)
fig.savefig(f'../figures/Fig_residuals.pdf'); fig.savefig(f'../figures/Fig_residuals.png'); plt.close(fig)

# ---------- SHAP: full grid vs small designs (GPR, efficiency) ----------
FN = ['Lean loading', 'Gas flow', 'Liquid flow', 'Rotor speed', 'Temperature']
sh = []
for sv in ([] if os.path.exists(f'{OUT}/shap_mean_abs.csv') else L.SOLVS):
    X, Y, ym = L.solvent_arrays(sv, 'eta'); gi = {tuple(r.astype(int)): i for i, r in enumerate(X)}
    R = np.random.default_rng(1000).integers(0, 2, 243)
    designs = {'Full factorial (243)': np.arange(243), 'Half-fraction FCCD (27)': np.array([gi[p] for p in L.fccd(half=True)]),
               'OFAT (11)': np.array([gi[p] for p in L.ofat()])}
    bg = shap.kmeans(X, 10)
    for dn, idx in designs.items():
        m = L.fit(X[idx], Y[idx, R[idx]])
        ex = shap.KernelExplainer(lambda Z: m.predict(Z), bg)
        sv_ = ex.shap_values(X, nsamples=64, silent=True)
        for j, f in enumerate(FN): sh.append(dict(solvent=sv, design=dn, factor=f, mean_abs=float(np.mean(np.abs(sv_[:, j])))))
    print('shap', sv, flush=True)
S = pd.DataFrame(sh) if sh else pd.read_csv(f'{OUT}/shap_mean_abs.csv'); S.to_csv(f'{OUT}/shap_mean_abs.csv', index=False)
DC = {'Full factorial (243)': '#1f2933', 'Half-fraction FCCD (27)': '#2a6fdb', 'OFAT (11)': '#e8590c'}
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=True)
for ax, sv, l in zip(axs, L.SOLVS, LET):
    g = S[S.solvent == sv]; y = np.arange(5)[::-1]
    for k, (dn, c) in enumerate(DC.items()):
        v = g[g.design == dn].set_index('factor').loc[FN].mean_abs.values
        ax.barh(y + (1 - k) * 0.26, v, height=0.25, color=c, label=dn)
    ax.set_yticks(np.arange(5)[::-1]); ax.set_yticklabels(FN); ax.set_title(sv)
    ax.text(-0.08 if l != 'a' else -0.55, 1.07, l, transform=ax.transAxes, fontweight='bold', fontsize=9)
fig.supxlabel('Mean |SHAP value| on predicted η (percentage points)', fontsize=8, y=-0.05)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,bbox_to_anchor=(0.5,-0.16))
fig.savefig(f'../figures/Fig_shap.pdf'); fig.savefig(f'../figures/Fig_shap.png'); plt.close(fig)

# ---------- response surfaces eta(L, T) at mid G, QL, N ----------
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
        ax.scatter(0.2 + 0.2 * X[mid, 0], 50 + 10 * X[mid, 4], s=10, facecolor='none', edgecolor='white', lw=0.6)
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
fig.legend(handles=[Patch(color='#2b8a3e', label='window, found'), Patch(color='#f59f00', label='window, missed'), Patch(color='#e03131', label='false alarm'), Patch(color='#eef0f3', label='outside window')],
           loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=7, handlelength=1)
fig.savefig(f'../figures/Fig_window_map.pdf'); fig.savefig(f'../figures/Fig_window_map.png'); plt.close(fig)
pd.DataFrame(summary).to_csv(f'{OUT}/window_map_summary.csv', index=False)
print(pd.DataFrame(summary).to_string()); print(S.pivot_table(index=['solvent', 'design'], columns='factor', values='mean_abs').round(2).to_string())
