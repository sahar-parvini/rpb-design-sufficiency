"""Benchmark figures: learning curves (Fig. 6), recovery matrix (Fig. 7), raincloud (Fig. S3),
parallel coordinates (Fig. S4), biomethane-window runs (Fig. 8), extrapolation (Fig. 10) and model matrix (Fig. S1).
Inputs: ../results/eta_all_scored.csv, ../results/lnkga_*.csv, ../results/ls_*.csv, ../results/extrap.csv,
../results/models.csv, ../results/sel_points.json. Run from the code/ folder after run_*.py and summarise.py.
Output file names follow the v5 draft numbering (Fig2..Fig7); see FILES_TO_FIGURES.txt for the manuscript numbers."""
import glob, json, os
import numpy as np, pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.interpolate import PchipInterpolator
from style import *
from common import *

os.makedirs('../figures', exist_ok=True)
SOLVS = ['MEA30', 'MEA24/PZ6', 'MEA18/PZ12', 'MDEA24/PZ6']
d = load()
floor = {}
for resp in ('eta', 'lnkga', 'pur'):
    for s in SOLVS:
        _, Y, _ = solvent_arrays(d, s, resp)
        floor[(resp, s)] = np.sqrt(np.nanmean((Y[:, 0] - Y[:, 1]) ** 2) / 2) / np.sqrt(2)
E = pd.read_csv('../results/eta_all_scored.csv')
K = pd.concat([pd.read_csv(f) for f in glob.glob('../results/lnkga_*.csv') if 'summary' not in f])
E['ratio'] = E.rmse / E.solvent.map(lambda s: floor[('eta', s)])
K['ratio'] = K.rmse / K.solvent.map(lambda s: floor[('lnkga', s)])
LINES = ['Random', 'AL-rand10', 'AL-FCCDhalf']; FIXED = ['OFAT', 'FCCD-half', 'BBD', 'FCCD', 'Dopt']


def save(fig, name):
    fig.savefig(f'../figures/{name}.png'); fig.savefig(f'../figures/{name}.pdf'); plt.close(fig)


# ======================= learning curves (manuscript Fig. 6) =======================
fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 2.75))
for ax, R, ttl, let in ((axs[0], E, 'CO$_2$ removal efficiency', 'a'), (axs[1], K, 'ln $K_Ga$', 'b')):
    curves = {}
    for st in LINES:
        g = R[R.strategy == st].groupby('n').ratio
        md, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75); curves[st] = md
        ax.fill_between(md.index, q1, q3, color=STRAT[st], alpha=0.14, lw=0)
        ax.plot(md.index, md, color=STRAT[st], lw=1.6)
        ax.text(md.index[-1] * 1.04, md.values[-1] * {'Random': 1.0, 'AL-rand10': 1.09, 'AL-FCCDhalf': 0.92}[st], SHORT[st], color=STRAT[st], fontsize=6.5, va='center', fontweight='bold')
    for st in FIXED:
        g = R[R.strategy == st].groupby('n').ratio.median()
        ax.plot(g.index, g.values, MARK[st], color=STRAT[st], ms=5.5, mec='white', mew=0.8, ls='none', zorder=6)
    ax.axhline(1, color=INK, lw=0.8, ls=(0, (3, 2)))
    ax.text(12, 1.06, 'replicate noise floor σ$_e$/√2', fontsize=6.2, color=INK, va='bottom')
    a60 = curves['AL-rand10'].loc[60]; rc = curves['Random']
    n_eq = float(np.interp(-a60, -rc.values, rc.index.values))
    ax.annotate('', xy=(n_eq, a60), xytext=(60, a60), arrowprops=dict(arrowstyle='<->', color=INK2, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(n_eq * 1.06, a60, f'equal accuracy:\nAL-R 60 runs\nrandom {n_eq:.0f} runs', fontsize=5.6, ha='left', va='center', color=INK2, linespacing=1.15)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xticks([11, 21, 41, 60, 100, 150, 243]); ax.set_xticklabels([11, 21, 41, 60, 100, 150, 243])
    ax.set_yticks([1, 2, 4, 8]); ax.set_yticklabels(['1', '2', '4', '8']); ax.minorticks_off()
    ax.set_ylim(0.8, 13); ax.set_xlim(10, 330)
    ax.set_xlabel('Runs per absorbent'); ax.set_title(ttl, loc='left'); panel(ax, let)
axs[0].set_ylabel('RMSE / noise floor')
h = [Line2D([], [], color=STRAT[s], lw=1.6, label=NAME[s]) for s in LINES] + \
    [Line2D([], [], marker=MARK[s], color=STRAT[s], ls='none', ms=5, mec='white', label=NAME[s]) for s in FIXED]
fig.legend(handles=h, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handletextpad=0.4)
save(fig, 'Fig2_learning_curves')

# ======================= recovery matrix (manuscript Fig. 7) =======================
cols = [11, 15, 21, 27, 35, 41, 60, 100, 150, 243]
cmap_n = lambda n: 41 if n == 43 else n
rows = ['Random', 'AL-rand10', 'AL-FCCDhalf', 'Dopt', 'OFAT', 'FCCD-half', 'BBD', 'FCCD']
crit = [('rev_ok', 'Temperature-effect reversal (averaged)', E),
        ('combo_ok', 'Reversal in ≥ 90% of operating cells', E),
        ('Lstar_ok', 'L* within ±0.05 mol mol$^{-1}$ (MEA-based)', E[E.solvent != 'MDEA24/PZ6']),
        ('rank_ok', 'Factor-importance ranking', E)]
fig, axs = plt.subplots(2, 2, figsize=(DOUBLE, 4.3))
for ax, (c, ttl, R), let in zip(axs.ravel(), crit, 'abcd'):
    ax.grid(False)
    P = R.assign(nc=R.n.map(cmap_n)).groupby(['strategy', 'nc'])[c].mean()
    for i, st in enumerate(rows):
        for j, n in enumerate(cols):
            if (st, n) in P.index:
                v = P[(st, n)]
                ax.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, color=BLUES(0.08 + 0.92 * v), lw=0))
                if v >= 0.9:
                    ax.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec=INK, lw=0.9))
                ax.text(j, i, f'{v:.2f}'.replace('1.00', '1').replace('0.00', '0'), ha='center', va='center',
                        fontsize=5.6, color='white' if v > 0.55 else INK)
            else:
                ax.plot(j, i, '.', color='#d9dee4', ms=2)
    ax.set_xlim(-0.6, len(cols) - 0.4); ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([('41/43' if n == 41 else n) for n in cols])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([SHORT[r] for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(STRAT[r]); t.set_fontweight('bold')
    ax.tick_params(length=0); ax.spines['left'].set_visible(False); ax.spines['bottom'].set_visible(False)
    ax.axhline(3.5, color='#bfc6ce', lw=0.6)
    ax.set_title(ttl, loc='left'); panel(ax, let, x=-0.08)
    if let in 'cd':
        ax.set_xlabel('Runs per absorbent')
fig.text(0.5, -0.01, 'Cell value: fraction of 100 seeds × absorbents recovering the full-factorial conclusion; outlined cells ≥ 0.90.',
         ha='center', fontsize=6.3, color=INK2)
fig.tight_layout(h_pad=1.2, w_pad=2.0)
save(fig, 'Fig3_recovery_matrix')

# ======================= raincloud (manuscript Fig. S3) =======================
groups = [('27 runs', [('Random', 27), ('Dopt', 27), ('AL-rand10', 27), ('FCCD-half', 27)]),
          ('41–43 runs', [('BBD', 41), ('Dopt', 41), ('Random', 41), ('FCCD', 43), ('AL-rand10', 41), ('AL-FCCDhalf', 41)])]
fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 2.9), sharex=True)
rng = np.random.default_rng(0)
for ax, (ttl, items), let in zip(axs, groups, 'ab'):
    ax.grid(axis='y', visible=False)
    for i, (st, n) in enumerate(items):
        v = E[(E.strategy == st) & (E.n == n)].ratio.values
        grid = np.linspace(v.min(), v.max(), 300)
        bw = 1.06 * v.std() * len(v) ** -0.2
        dens = np.exp(-0.5 * ((grid[:, None] - v[None]) / bw) ** 2).sum(1); dens = dens / dens.max() * 0.42
        ax.fill_between(grid, i + 0.08, i + 0.08 + dens, color=STRAT[st], alpha=0.55, lw=0)
        ax.plot(grid, i + 0.08 + dens, color=STRAT[st], lw=0.8)
        ax.scatter(v, i - 0.2 + rng.uniform(-0.1, 0.1, len(v)), s=2.5, color=STRAT[st], alpha=0.45, lw=0)
        q1, md, q3 = np.quantile(v, [.25, .5, .75])
        ax.plot([q1, q3], [i - 0.2, i - 0.2], color=INK, lw=1.8, solid_capstyle='butt')
        ax.plot(md, i - 0.2, 'o', ms=3.6, mfc='white', mec=INK, mew=0.9)
        ax.text(10.6, i + 0.05, f'{md:.2f}', fontsize=6.3, va='center', ha='right', color=INK)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([f'{SHORT[s]} ({n})' for s, n in items])
    for t, (s, n) in zip(ax.get_yticklabels(), items):
        t.set_color(STRAT[s]); t.set_fontweight('bold')
    ax.set_ylim(-0.6, len(items) - 0.25); ax.set_xlim(1.4, 10.8)
    ax.set_xlabel('RMSE / noise floor, CO$_2$ removal efficiency'); ax.set_title(ttl, loc='left'); panel(ax, let, x=-0.2)
    ax.text(10.6, len(items) - 0.35, 'median', fontsize=6, ha='right', color=INK2)
fig.tight_layout(w_pad=3)
save(fig, 'Fig4_raincloud')

# ======================= parallel coordinates (manuscript Fig. S4) =======================
if not os.path.exists('../results/sel_points.json'):
    print('Fig. S4 skipped: ../results/sel_points.json not found (see FILES_TO_FIGURES.txt)')
else:
    S = json.load(open('../results/sel_points.json')); Xg = np.array(S['X']); feas = S['feasible']
    names = [('BBD', 'BBD', STRAT['BBD']), ('FCCD', 'FCCD', STRAT['FCCD']), ('AL (uncertainty)', 'AL-R', STRAT['AL-rand10']),
             ('Level-set AL', 'LS-AL', STRAT['LS-rand10'])]
    fig, axs = plt.subplots(1, 4, figsize=(DOUBLE, 2.45), sharey=True)
    xs = np.arange(5); xf = np.linspace(0, 4, 200)
    jit = np.random.default_rng(3)


    def curve(y):
        xx = np.concatenate([[0], np.repeat(np.arange(1, 4), 2) + np.tile([-0.08, 0.08], 3), [4]])
        yy = np.concatenate([[y[0]], np.repeat(y[1:4], 2), [y[4]]])
        return PchipInterpolator(xx, yy)(xf)


    for ax, (key, lab, col) in zip(axs, names):
        ax.grid(False)
        for x in xs:
            ax.axvline(x, color='#c9d0d8', lw=0.8, zorder=0)
        for i in feas:
            ax.plot(xf, curve(Xg[i] + jit.uniform(-0.06, 0.06, 5)), color='#c0262a', lw=2.4, alpha=0.10, zorder=1)
        sel = S[key]; nf = 0
        for i in sel:
            y = Xg[i] + jit.uniform(-0.1, 0.1, 5); f = i in feas; nf += f
            ax.plot(xf, curve(y), color='#c0262a' if f else col, lw=1.1 if f else 0.6, alpha=0.95 if f else 0.45, zorder=3 if f else 2)
        ax.set_xticks(xs); ax.set_xticklabels(['Lean\nloading', 'Gas\nflow', 'Liquid\nflow', 'Rotor\nspeed', 'Temp.'], fontsize=6.3)
        ax.set_yticks([-1, 0, 1]); ax.set_yticklabels(['low', 'mid', 'high']); ax.tick_params(length=0)
        ax.spines['left'].set_visible(False); ax.spines['bottom'].set_visible(False)
        ax.set_title(f'{lab}: {len(sel)} runs', loc='left', color=col, fontweight='bold', fontsize=7.5)
        ax.text(0.0, 1.0, f'{nf} of {len(feas)} window conditions sampled', transform=ax.transAxes, fontsize=6, color='#c0262a', va='bottom')
        ax.set_ylim(-1.35, 1.35)
    for ax, let in zip(axs, 'abcd'):
        panel(ax, let, x=-0.04, y=1.09)
    fig.tight_layout(w_pad=0.6)
    save(fig, 'Fig5_parallel_coordinates')

# ======================= biomethane window (manuscript Fig. 8) =======================
L = pd.concat([pd.read_csv(f) for f in glob.glob('../results/ls_*.csv')]); L['ok'] = L.bacc >= 0.95


def need(g):
    p = g.groupby('n').ok.mean().sort_index()
    for i, n in enumerate(p.index):
        if (p.iloc[i:] >= 0.9).all():
            return n
    return np.nan


order = ['LS-rand10', 'LS-FCCDhalf', 'AL-unc', 'Random', 'Dopt', 'FCCD', 'FCCD-half', 'BBD', 'OFAT']
nm6 = {'LS-rand10': 'Level-set AL', 'LS-FCCDhalf': 'Level-set AL, half-FCCD start', 'AL-unc': 'Uncertainty AL',
       'Random': 'Random', 'Dopt': 'D-optimal', 'FCCD': 'Face-centred CCD (43)', 'FCCD-half': 'Half-fraction FCCD (27)',
       'BBD': 'Box–Behnken (41)', 'OFAT': 'OFAT (11)'}
smk = {'MEA30': 'o', 'MEA24/PZ6': 's', 'MEA18/PZ12': 'D', 'MDEA24/PZ6': '^'}
scol = {'MEA30': C['blue'], 'MEA24/PZ6': C['orange'], 'MEA18/PZ12': C['violet'], 'MDEA24/PZ6': C['red']}
fig = plt.figure(figsize=(DOUBLE, 2.8)); gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.45)
ax = fig.add_subplot(gs[0]); ax.grid(axis='y', visible=False)
NM = 330
for i, st in enumerate(order):
    vals = []
    for s in SOLVS:
        v = need(L[(L.solvent == s) & (L.strategy == st)]); vals.append(v)
        x = NM if np.isnan(v) else v
        ax.plot(x, i + (SOLVS.index(s) - 1.5) * 0.13, smk[s], color=scol[s], ms=4.6, mec='white', mew=0.6,
                alpha=0.35 if np.isnan(v) else 1, zorder=4)
    ok = [v for v in vals if not np.isnan(v)]
    if len(ok) > 1:
        ax.plot([min(ok), max(ok)], [i, i], color='#c9d0d8', lw=3.2, zorder=1, solid_capstyle='round')
ax.axvspan(270, 400, color='#f3f4f6', zorder=0); ax.text(NM, -0.95, 'not\nreached', ha='center', fontsize=6, color=INK2, va='top')
ax.set_xscale('log'); ax.set_xlim(9, 400); ax.minorticks_off()
ax.set_xticks([11, 21, 41, 60, 100, 243]); ax.set_xticklabels([11, 21, 41, 60, 100, 243])
ax.set_yticks(range(len(order))); ax.set_yticklabels([nm6[s] for s in order]); ax.set_ylim(len(order) - 0.5, -1.0)
ax.set_xlabel('Runs per absorbent to classify the CH$_4$ ≥ 97.5% window\n(balanced accuracy ≥ 0.95 in ≥ 90% of seeds)')
ax.legend(handles=[Line2D([], [], marker=smk[s], color=scol[s], ls='none', ms=4.6, mec='white', label=s) for s in SOLVS],
          loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=6.2, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.2)
panel(ax, 'a', x=-0.45)
ax2 = fig.add_subplot(gs[1]); s = 'MDEA24/PZ6'; g0 = L[L.solvent == s]
for st, ls in (('Random', '-'), ('AL-unc', '-'), ('LS-rand10', '-'), ('LS-FCCDhalf', (0, (3, 1.5)))):
    g = g0[g0.strategy == st].groupby('n').ok.mean()
    ax2.plot(g.index, g.values, color=STRAT[st], lw=1.6, ls=ls, label=nm6[st])
for st in ['OFAT', 'FCCD-half', 'BBD', 'FCCD', 'Dopt']:
    g = g0[g0.strategy == st].groupby('n').ok.mean()
    ax2.plot(g.index, g.values, MARK[st], color=STRAT[st], ms=4.6, mec='white', mew=0.7, ls='none')
ax2.axhline(0.9, color=INK, lw=0.7, ls=(0, (3, 2))); ax2.set_xscale('log'); ax2.minorticks_off()
ax2.set_xticks([11, 27, 60, 150, 243]); ax2.set_xticklabels([11, 27, 60, 150, 243]); ax2.set_ylim(-0.03, 1.05)
ax2.set_xlabel('Runs per absorbent'); ax2.set_ylabel('Fraction of seeds reaching target')
ax2.set_title('MDEA24/PZ6: 6 of 243 conditions in window', loc='left', fontsize=7.3)
ax2.legend(loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=6, handlelength=1.8, columnspacing=1.0)
panel(ax2, 'b', x=-0.2)
save(fig, 'Fig6_feasible_window')

# ======================= extrapolation (manuscript Fig. 10) =======================
X7 = pd.read_csv('../results/extrap.csv')
fl = {'L': 'Lean loading', 'G': 'Gas flow', 'Lq': 'Liquid flow', 'T': 'Temperature', 'N': 'Rotor speed'}
cases = [(f, e) for f in ['L', 'G', 'Lq', 'T', 'N'] for e in (1, -1)]
models = ['GPR', 'RSM', 'RF']; mlab = ['GPR', 'Quadratic\nRSM', 'Random\nforest']
Rm = np.array([[X7[(X7.factor == f) & (X7.edge == e) & (X7.model == m)].rmse.median() for m in models] for f, e in cases])
Bm = np.array([[X7[(X7.factor == f) & (X7.edge == e) & (X7.model == m)].bias.median() for m in models] for f, e in cases])
ip = np.array([X7[(X7.factor == 'interp') & (X7.model == m)].rmse.median() for m in models])
fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.78, 3.3))
ylabels = [f'{fl[f]}, {"high" if e == 1 else "low"}' for f, e in cases]
for ax, M, cm, vmin, vmax, ttl, let, fmt in (
        (axs[0], np.vstack([ip, Rm]), BLUES, 0, 35, 'RMSE on withheld conditions (pp)', 'a', '{:.1f}'),
        (axs[1], Bm, DIV, -32, 32, 'Mean bias, predicted − measured (pp)', 'b', '{:+.1f}')):
    ax.grid(False)
    ax.imshow(M, cmap=cm, vmin=vmin, vmax=vmax, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]; dark = (abs(v) / vmax > 0.5) if cm is DIV else (v / vmax > 0.45)
            ax.text(j, i, fmt.format(v), ha='center', va='center', fontsize=6.3, color='white' if dark else INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(mlab); ax.xaxis.tick_top(); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(ttl, loc='left', pad=22, fontsize=7.5); panel(ax, let, x=-0.02, y=1.13)
    if let == 'a':
        ax.set_yticks(range(len(cases) + 1)); ax.set_yticklabels(['Interpolation (random split)'] + ylabels)
        ax.axhline(0.5, color='white', lw=2)
    else:
        ax.set_yticks(range(len(cases))); ax.set_yticklabels(ylabels)
    for k in range(2, len(cases), 2):
        ax.axhline(k - 0.5 + (1 if let == 'a' else 0), color='white', lw=1.2)
fig.tight_layout(w_pad=1.5)
save(fig, 'Fig7_extrapolation')

# ======================= strategy x model matrix (manuscript Fig. S1) =======================
Mm = pd.read_csv('../results/models.csv')
Mm['ratio'] = Mm.rmse / Mm.solvent.map(lambda s: floor[('eta', s)])
rowsS = [('Random', 27), ('Half-FCCD', 27), ('Random', 41), ('BBD', 41), ('D-optimal', 41), ('FCCD', 43), ('Random', 60),
         ('Random', 100), ('Random', 150)]
modS = ['GPR', 'ANN', 'XGBoost', 'RSM', 'RF']
Z = np.array([[Mm[(Mm.strategy == s) & (Mm.n == n) & (Mm.model == m)].ratio.median() for m in modS] for s, n in rowsS])
fig, ax = plt.subplots(figsize=(DOUBLE * 0.55, 3.0)); ax.grid(False)
ax.imshow(np.log(Z), cmap=BLUES, vmin=np.log(1), vmax=np.log(13), aspect='auto')
for i in range(Z.shape[0]):
    best = np.argmin(Z[i])
    for j in range(Z.shape[1]):
        ax.text(j, i, f'{Z[i, j]:.1f}', ha='center', va='center', fontsize=6.3, fontweight='bold' if j == best else 'normal',
                color='white' if Z[i, j] > 4.5 else INK)
ax.set_xticks(range(len(modS))); ax.set_xticklabels(['GPR', 'ANN', 'XGBoost', 'Quadratic\nRSM', 'Random\nforest'])
ax.xaxis.tick_top(); ax.set_yticks(range(len(rowsS))); ax.set_yticklabels([f'{s} ({n})' for s, n in rowsS]); ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title('Median RMSE / noise floor, CO$_2$ removal efficiency (bold: best model per row)', loc='left', pad=24, fontsize=7)
save(fig, 'FigS1_model_matrix')
print('done')
