"""Shared figure style for Paper 2 (Elsevier: Arial-metric sans, 300+ dpi, single 90 mm / double 190 mm columns)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4
DOUBLE = 190 * MM
plt.rcParams.update({
    'font.family': 'Liberation Sans', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'mathtext.fontset': 'custom',
    'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7, 'axes.edgecolor': '#3a3a3a',
    'axes.labelcolor': '#1f1f1f', 'xtick.color': '#3a3a3a', 'ytick.color': '#3a3a3a', 'xtick.major.width': 0.7,
    'ytick.major.width': 0.7, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.grid': True,
    'grid.color': '#ebebeb', 'grid.linewidth': 0.5, 'legend.frameon': False, 'savefig.dpi': 600,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'lines.solid_capstyle': 'round'})

INK, INK2, MUTED = '#1f1f1f', '#4a4a4a', '#9aa3ad'
# validated categorical palette, fixed order
C = dict(blue='#257de0', orange='#f47230', aqua='#00b894', yellow='#f2a600', magenta='#ee7fac', green='#008a17',
         violet='#6a4ce2', red='#ec4647')
STRAT = {'Random': C['blue'], 'AL-rand10': C['orange'], 'AL-FCCDhalf': C['aqua'], 'OFAT': C['yellow'],
         'FCCD-half': C['magenta'], 'BBD': C['green'], 'FCCD': C['violet'], 'Dopt': C['red'],
         'LS-rand10': C['aqua'], 'LS-FCCDhalf': C['aqua'], 'AL-unc': C['orange']}
NAME = {'Random': 'Random', 'AL-rand10': 'Active learning (AL-R)', 'AL-FCCDhalf': 'AL, half-FCCD start (AL-F)',
        'OFAT': 'OFAT', 'FCCD-half': 'Half-fraction FCCD', 'BBD': 'Box–Behnken', 'FCCD': 'Face-centred CCD',
        'Dopt': 'D-optimal', 'LS-rand10': 'Level-set AL', 'LS-FCCDhalf': 'Level-set AL, half-FCCD start',
        'AL-unc': 'Uncertainty AL'}
SHORT = {'Random': 'Random', 'AL-rand10': 'AL-R', 'AL-FCCDhalf': 'AL-F', 'OFAT': 'OFAT', 'FCCD-half': 'Half-FCCD',
         'BBD': 'BBD', 'FCCD': 'FCCD', 'Dopt': 'D-opt.', 'LS-rand10': 'LS-AL', 'LS-FCCDhalf': 'LS-AL-F', 'AL-unc': 'AL-R'}
MARK = {'OFAT': 'v', 'FCCD-half': 'D', 'BBD': 's', 'FCCD': '^', 'Dopt': 'o'}
BLUES = LinearSegmentedColormap.from_list('blues', ['#f3f8fe', '#cce3fd', '#84b9f3', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
DIV = LinearSegmentedColormap.from_list('div', ['#0e3d7e', '#338ced', '#b6d5f8', '#efefef', '#f9c3c3', '#ec4647', '#8e1b1d'])


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right', color=INK)
