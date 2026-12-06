"""Fig. 8 (v16): prediction of CO2 removal efficiency on a common held-out test set (49 conditions per seed,
withheld before any selection). Ratio = test RMSE of the strategy / test RMSE of a GPR trained on all 194 pool
conditions (same seed). Reads ../results/ho_eta_<solvent>.csv (from run_holdout.py)."""
import glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 600, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'legend.frameon': False,
                     'axes.titlelocation': 'left', 'axes.titlesize': 8})
A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('../results/ho_eta_M*.csv'))])
ref = A[A.strategy == 'Pool-all'].set_index(['solvent', 'seed']).rmse_test
A['ratio'] = A.rmse_test / [ref[(s, d)] for s, d in zip(A.solvent, A.seed)]
col = {'Random': '#257de0', 'AL-unc': '#f47230'}; lab = {'Random': 'Random', 'AL-unc': 'Uncertainty-based AL'}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
for st in ('Random', 'AL-unc'):
    g = A[A.strategy == st].groupby('n').ratio
    a1.plot(g.median().index, g.median().values, color=col[st], lw=1.4, label=lab[st])
    a1.fill_between(g.median().index, g.quantile(.25).values, g.quantile(.75).values, color=col[st], alpha=.18, lw=0)
    for s, gs in A[A.strategy == st].groupby('solvent'):
        f = (gs.ratio <= 1.10).groupby(gs.n).mean()
        a2.plot(f.index, f.values, color=col[st], lw=0.9, alpha=0.85, label=lab[st] if s == 'MEA30' else None)
for st, mk, nm in (('OFAT', 'v', 'OFAT'), ('FCCD-half', 'D', 'Half-fraction FCCD'), ('BBD', 's', 'BBD'), ('FCCD', '^', 'FCCD')):
    g = A[A.strategy == st]
    a1.plot(g.n.median(), g.ratio.median(), mk, ms=4.5, mfc='white', mec='#333333', mew=0.9, label=nm)
for y, t in ((1.10, '1.10'), (1.5, '1.5')):
    a1.axhline(y, color='#888888', lw=0.7, ls='--'); a1.text(7.3, y*1.03, t, fontsize=6, color='#555555', va='bottom')
a1.set_xscale('log'); a1.set_yscale('log')
for ax in (a1, a2):
    ax.set_xscale('log'); ax.set_xticks([7, 15, 27, 41, 60, 100, 150]); ax.set_xticklabels(['7', '15', '27', '41', '60', '100', '150'])
    ax.set_xlabel('Runs per absorbent (outside the test set)')
a1.set_yticks([1, 1.5, 2, 4, 8, 16]); a1.set_yticklabels(['1', '1.5', '2', '4', '8', '16'])
a1.set_ylabel('Test RMSE / whole-pool RMSE'); a1.set_title('a  Error on the common held-out conditions')
a1.legend(fontsize=6.3, loc='upper right', ncol=1)
a2.axhline(0.9, color='#888888', lw=0.7, ls='--'); a2.set_ylim(0, 1.02)
a2.set_ylabel('Fraction of seeds with ratio ≤ 1.10'); a2.set_title('b  Seeds meeting the prediction criterion')
a2.legend(fontsize=6.3, loc='center left'); a2.text(7.3, 0.92, '0.90', fontsize=6, color='#555555')
fig.tight_layout(); fig.savefig('../figures/Fig_holdout_v16.pdf'); fig.savefig('../figures/Fig_holdout_v16.png')
print(A[A.strategy.isin(['Random','AL-unc'])&(A.n==150)].groupby(['strategy','solvent']).ratio.apply(lambda r:(r<=1.1).mean()))
