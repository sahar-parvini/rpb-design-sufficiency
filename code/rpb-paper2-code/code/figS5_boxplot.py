"""Fig. S5 — measured CO2 removal efficiency of the full factorial (replicate means per condition). Run from code/."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
DATA = '../data/RPB_2_runs_EXP_data.xlsx'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 600, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'axes.titlelocation': 'left', 'axes.titlesize': 8})
os.makedirs('../figures', exist_ok=True)
RENAME = {'Lean loading set (mol/mol)': 'L', 'Gas flow set (m3/h)': 'G', 'Solvent flow set (m3/h)': 'Lq', 'Rotor speed (rpm)': 'N',
          'Temperature set (°C)': 'T', 'CO2 removal efficiency (%)': 'eta'}
d = pd.read_excel(DATA, 'Runs').rename(columns=RENAME); d['eta'] = pd.to_numeric(d['eta'], errors='coerce')
m = d.groupby(['Solvent', 'L', 'G', 'Lq', 'N', 'T'], as_index=False).eta.mean()
order = ['MEA18/PZ12', 'MEA24/PZ6', 'MEA30', 'MDEA24/PZ6']
TC = {40: '#9ecae1', 50: '#4292c6', 60: '#08306b'}
fig = plt.figure(figsize=(7.2, 3.4)); gs = fig.add_gridspec(1, 5, width_ratios=[1.45, 1, 1, 1, 1], wspace=0.12)
ax = fig.add_subplot(gs[0]); rng = np.random.default_rng(0)
data = [m[m.Solvent == s].eta.values for s in order]
ax.boxplot(data, widths=0.55, showfliers=False, medianprops=dict(color='#1f2933', lw=1.4), boxprops=dict(color='#52606d'),
           whiskerprops=dict(color='#52606d'), capprops=dict(color='#52606d'))
for i, v in enumerate(data):
    ax.scatter(i + 1 + rng.uniform(-0.18, 0.18, len(v)), v, s=3, color='#2a6fdb', alpha=0.35, lw=0, zorder=0)
ax.set_xticks(range(1, 5)); ax.set_xticklabels(order, rotation=35, ha='right', rotation_mode='anchor')
ax.set_ylabel('CO$_2$ removal efficiency (%)'); ax.set_ylim(-3, 103); ax.set_title('Absorbent ranking')
ax.text(-0.28, 1.04, 'a', transform=ax.transAxes, fontweight='bold', fontsize=9)
for k, s in enumerate(['MEA30', 'MEA24/PZ6', 'MEA18/PZ12', 'MDEA24/PZ6']):
    a = fig.add_subplot(gs[k + 1], sharey=ax); q = m[m.Solvent == s]
    for i, L_ in enumerate([0.0, 0.2, 0.4]):
        for j, T_ in enumerate([40, 50, 60]):
            v = q[(q.L == L_) & (q['T'] == T_)].eta.values
            a.boxplot([v], positions=[i + (j - 1) * 0.27], widths=0.22, showfliers=False, patch_artist=True,
                      medianprops=dict(color='white', lw=1), boxprops=dict(facecolor=TC[T_], edgecolor=TC[T_]),
                      whiskerprops=dict(color=TC[T_]), capprops=dict(color=TC[T_]))
    a.set_xticks([0, 1, 2]); a.set_xticklabels(['0', '0.2', '0.4']); a.set_title(s); a.tick_params(labelleft=False)
    if k == 0: a.text(-0.12, 1.04, 'b', transform=a.transAxes, fontweight='bold', fontsize=9)
    if k == 3: a.set_xlabel('Lean loading (mol mol$^{-1}$)', x=-1.1)
fig.legend(handles=[Patch(color=TC[t], label=f'{t} °C') for t in (40, 50, 60)], loc='upper right', bbox_to_anchor=(0.99, 1.06),
           ncol=3, fontsize=8, handlelength=1, title='Absorbent feed temperature', title_fontsize=8)
fig.savefig('../figures/FigS5_boxplot_efficiency.pdf'); fig.savefig('../figures/FigS5_boxplot_efficiency.png')
print('ok')
