"""Fig. 1 — data-driven graphical workflow."""
import json, itertools, warnings
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Ck
from style import *
from common import *

warnings.filterwarnings('ignore')
d = load('../data/RPB_2_runs_EXP_data.xlsx')
SOLVS = ['MEA30', 'MEA24/PZ6', 'MEA18/PZ12', 'MDEA24/PZ6']


def mosaic(Xc, v):
    """9 x 27 mosaic: rows = (L, T), cols = (G, Lq, N)."""
    M = np.full((9, 27), np.nan)
    for x, val in zip(Xc.astype(int) + 1, v):
        r = x[0] * 3 + x[4]; c = x[1] * 9 + x[2] * 3 + x[3]
        M[r, c] = val
    return M


fig = plt.figure(figsize=(DOUBLE, 3.25))
W, H = fig.get_size_inches()
# stage frames
stages = [(0.000, 0.262, 'Ground truth', '4 absorbents × 3$^5$ conditions × 2 replicates'),
          (0.287, 0.200, 'Sampling', 'strategy selects runs from the pool'),
          (0.512, 0.250, 'Surrogate', 'one replicate per selected run'),
          (0.787, 0.213, 'Evaluation', 'against the full-factorial truth')]
for x0, w, t, sub in stages:
    fig.patches.append(FancyBboxPatch((x0, 0.0), w, 0.995, boxstyle='round,pad=0,rounding_size=0.012',
                                      transform=fig.transFigure, fc='#f7f9fc', ec='#d5dde8', lw=0.7, zorder=-5))
    fig.text(x0 + 0.012, 0.955, t, fontsize=8.5, fontweight='bold', color=INK, va='top')
    fig.text(x0 + 0.012, 0.895, sub, fontsize=6.3, color=INK2, va='top')
for xa in (0.262, 0.487, 0.762):
    fig.patches.append(FancyArrowPatch((xa + 0.003, 0.5), (xa + 0.022, 0.5), transform=fig.transFigure,
                                       arrowstyle='-|>', mutation_scale=9, color='#5b6b7d', lw=1.1))

# (a) four mosaics of measured efficiency
pos = [(0.018, 0.47), (0.140, 0.47), (0.018, 0.10), (0.140, 0.10)]
for (x0, y0), s in zip(pos, SOLVS):
    X, Y, yref = solvent_arrays(d, s, 'eta')
    ax = fig.add_axes([x0, y0, 0.108, 0.27])
    im = ax.imshow(mosaic(X, yref), cmap=BLUES, vmin=0, vmax=100, aspect='auto', interpolation='nearest')
    for k in (3, 6):
        ax.axhline(k - 0.5, color='white', lw=0.8)
    for k in (9, 18):
        ax.axvline(k - 0.5, color='white', lw=0.8)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(s, fontsize=6.5, pad=2, color=INK)
    if s in ('MEA30', 'MEA18/PZ12'):
        for kk, lab in enumerate(['L = 0', '0.2', '0.4']):
            ax.text(-0.8, kk * 3 + 1, lab, fontsize=5.2, ha='right', va='center', color=INK2)
    if s == 'MDEA24/PZ6' or s == 'MEA18/PZ12':
        ax.set_xlabel('gas × liquid × speed', fontsize=5.8, labelpad=1)
cax = fig.add_axes([0.040, 0.035, 0.18, 0.018])
cb = fig.colorbar(im, cax=cax, orientation='horizontal'); cb.outline.set_visible(False)
cb.set_ticks([0, 50, 100]); cb.ax.tick_params(labelsize=5.8, length=1.5, pad=1)
cb.set_label('CO$_2$ removal efficiency (%)', fontsize=5.8, labelpad=1)

# (b) sampling: which cells each strategy picks (MEA30)
S = json.load(open('results/sel_points.json')); Xg = np.array(S['X'])
X, Y, yref = solvent_arrays(d, 'MEA30', 'eta'); gi = grid_index(X)
picks = [('Box–Behnken, 41 runs', S['BBD'], STRAT['BBD']),
         ('Half-fraction FCCD, 27 runs', [gi[p] for p in fccd(half=True)], STRAT['FCCD-half']),
         ('Level-set AL, 41 runs', S['Level-set AL'], STRAT['LS-rand10'])]
feas = set(S['feasible'])
for k, (lab, idx, col) in enumerate(picks):
    ax = fig.add_axes([0.300, 0.62 - k * 0.255, 0.175, 0.17])
    base = np.full((9, 27), 0.0); sel = mosaic(Xg[idx], np.ones(len(idx)))
    ax.imshow(base, cmap=LinearSegmentedColormap.from_list('g', ['#e4e9ef', '#e4e9ef']), aspect='auto')
    ax.imshow(np.where(np.isnan(sel), np.nan, 1), cmap=LinearSegmentedColormap.from_list('c', [col, col]), aspect='auto')
    for i in feas:
        x = Xg[i].astype(int) + 1; r = x[0] * 3 + x[4]; c = x[1] * 9 + x[2] * 3 + x[3]
        ax.plot(c, r, 'o', ms=1.6, color='#c0262a', mew=0, zorder=6)
    for kk in (3, 6):
        ax.axhline(kk - 0.5, color='white', lw=0.8)
    for kk in (9, 18):
        ax.axvline(kk - 0.5, color='white', lw=0.8)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(lab, fontsize=6.3, pad=2, loc='left', color=INK)
fig.text(0.300, 0.035, '● CH$_4$ ≥ 97.5 mol% (MEA30, 11 cells)', fontsize=5.8, color='#c0262a')

# (c) surrogate: GPR slice showing the loading × temperature reversal (MEA30, half-FCCD, one replicate)
rng = np.random.default_rng(1000); R = rng.integers(0, 2, 243)
idx = np.array([gi[p] for p in fccd(half=True)])
k = Ck(1.0) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 50), nu=2.5) + WhiteKernel(0.01, (1e-5, 1))
m = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=3, random_state=0).fit(X[idx], Y[idx, R[idx]])
ax = fig.add_axes([0.565, 0.17, 0.18, 0.62]); ax.grid(True)
Lc = np.linspace(-1, 1, 101)
for tl, col, lab in ((-1, C['blue'], '40 °C'), (1, C['red'], '60 °C')):
    Z = np.column_stack([Lc, np.zeros((101, 3)), np.full(101, tl)])
    mu, sd = m.predict(Z, return_std=True)
    ax.fill_between(0.2 + 0.2 * Lc, mu - 2 * sd, mu + 2 * sd, color=col, alpha=0.16, lw=0)
    ax.plot(0.2 + 0.2 * Lc, mu, color=col, lw=1.6)
    truth = [yref[gi[(l, 0, 0, 0, tl)]] for l in (-1, 0, 1)]
    ax.plot([0, 0.2, 0.4], truth, 'o', ms=3.6, mfc='white', mec=col, mew=1.1, zorder=5)
    ax.text(0.41, mu[-1] + (6 if tl == -1 else -6), lab, color=col, fontsize=6.5, va='center')
ax.set_xlim(-0.02, 0.48); ax.set_xlabel('Lean loading (mol mol$^{-1}$)', fontsize=6.5)
ax.set_ylabel('Efficiency (%)', fontsize=6.5); ax.tick_params(labelsize=6)
ax.text(0.02, 1.0, 'GP mean ± 2σ (27 runs)   ○ full-factorial mean', transform=ax.transAxes, fontsize=5.3, color=INK2, va='bottom')
ax.set_title('Gaussian process (common model)', fontsize=6.3, loc='left', pad=9, color=INK)

# (d) evaluation: four glyph cards
cards = [('O3 · Prediction', 'RMSE vs noise floor', 'curve'),
         ('O1 · Qualitative', 'T-effect reversal, L*', 'cross'),
         ('O1 · Rankings', 'factors, absorbents', 'bars'),
         ('O2 · Operating window', 'CH$_4$ ≥ 97.5 mol%', 'window')]
for k, (t, s, g) in enumerate(cards):
    y0 = 0.68 - k * 0.2
    fig.patches.append(FancyBboxPatch((0.800, y0), 0.188, 0.165, boxstyle='round,pad=0,rounding_size=0.01',
                                      transform=fig.transFigure, fc='white', ec='#d5dde8', lw=0.6))
    gx = fig.add_axes([0.806, y0 + 0.03, 0.04, 0.105]); gx.axis('off'); gx.set_xlim(0, 1); gx.set_ylim(0, 1); gx.set_zorder(20)
    if g == 'curve':
        xx = np.linspace(0.05, 0.95, 50); gx.plot(xx, 0.15 + 0.8 * np.exp(-3.2 * xx), color=C['blue'], lw=1.3)
        gx.axhline(0.18, color=INK2, lw=0.7, ls=(0, (2, 1.5)))
    elif g == 'cross':
        gx.plot([0.05, 0.95], [0.8, 0.15], color=C['blue'], lw=1.3); gx.plot([0.05, 0.95], [0.9, 0.05], color=C['red'], lw=1.3)
        gx.plot([0.05, 0.95], [0.8, 0.15], color=C['blue'], lw=1.3)
        gx.plot([0.5, 0.5], [0.0, 1.0], color=INK2, lw=0.6, ls=(0, (2, 1.5)))
    elif g == 'bars':
        for j, h in enumerate([0.9, 0.62, 0.5, 0.12, 0.08]):
            gx.add_patch(Rectangle((0.05 + j * 0.19, 0.05), 0.14, h, color=C['blue'] if j < 3 else MUTED, lw=0))
    else:
        for i in range(5):
            for j in range(5):
                f = (i + j) <= 2
                gx.add_patch(Rectangle((0.04 + j * 0.19, 0.04 + i * 0.19), 0.16, 0.16, color='#c0262a' if f else '#e4e9ef', lw=0))
    fig.text(0.852, y0 + 0.112, t, fontsize=6.2, fontweight='bold', color=INK, va='center')
    fig.text(0.852, y0 + 0.055, s, fontsize=5.4, color=INK2, va='center', wrap=True)
fig.text(0.894, 0.025, '100 seeds × 4 absorbents', fontsize=5.8, color=INK2, ha='center')
fig.savefig('figs/Fig1_workflow.png'); fig.savefig('figs/Fig1_workflow.pdf')
print('ok')
