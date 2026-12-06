"""Fig. S6 (v11): GPR efficiency error under three definitions versus runs per absorbent.
Reads ../results/v2_eta_all_scored.csv (from analyse_v2.py)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 600, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'legend.frameon': False,
                     'axes.titlelocation': 'left', 'axes.titlesize': 8})
E = pd.read_csv('../results/v2_eta_all_scored.csv')
defs = [('r_all', 'All 243 conditions vs replicate mean'), ('r_un', 'Unselected conditions vs replicate mean'),
        ('r_ho', 'All conditions vs unused replicate')]
col = {'Random': '#257de0', 'AL-rand10': '#f47230'}
lab = {'Random': 'Random', 'AL-rand10': 'Uncertainty AL'}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
for ax, (c, t), L in zip(axs, defs, 'abc'):
    for st in ('Random', 'AL-rand10'):
        g = E[E.strategy == st].groupby('n')[c]
        med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
        if c == 'r_un':
            med, q1, q3 = med[med.index < 243], q1[q1.index < 243], q3[q3.index < 243]
        ax.plot(med.index, med.values, color=col[st], lw=1.3, label=lab[st])
        ax.fill_between(med.index, q1.values, q3.values, color=col[st], alpha=.18, lw=0)
    for st, mk in (('FCCD-half', 'D'), ('BBD', 's'), ('FCCD', '^'), ('OFAT', 'v')):
        g = E[E.strategy == st]
        ax.plot(g.n.median(), g[c].median(), mk, ms=4, mfc='white', mec='#333333', mew=0.8, label=st.replace('FCCD-half', 'Half-FCCD'))
    ax.axhline(np.sqrt(2) if c == 'r_ho' else 1, color='#888888', lw=0.7, ls='--')
    ax.text(12, (np.sqrt(2) if c == 'r_ho' else 1) * 0.86, 'floor = √2' if c == 'r_ho' else 'floor = 1', fontsize=6, color='#666666')
    ax.set_xscale('log'); ax.set_xticks([11, 27, 41, 60, 100, 243]); ax.set_xticklabels(['11', '27', '41', '60', '100', '243'])
    ax.set_xlabel('Runs per absorbent'); ax.set_title(f'{L}  {t}', fontsize=7.5)
axs[0].set_ylabel('RMSE / noise floor'); axs[0].set_yscale('log'); axs[0].set_yticks([1, 2, 4, 8]); axs[0].set_yticklabels(['1', '2', '4', '8'])
axs[2].legend(fontsize=6.5, loc='upper right')
fig.tight_layout(); fig.savefig('../figures/FigS6_error_definitions.pdf'); fig.savefig('../figures/FigS6_error_definitions.png')
print('ok')
