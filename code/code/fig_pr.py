import os,sys,numpy as np,pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT='../results'; os.makedirs('../figures', exist_ok=True)
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':600,'savefig.bbox':'tight','pdf.fonttype':42,'legend.frameon':False,'axes.titlelocation':'left'})
COL={'MEA30':'#2a6fdb','MEA24/PZ6':'#e8590c','MEA18/PZ12':'#2b8a3e','MDEA24/PZ6':'#ae3ec9'};MK={'MEA30':'o','MEA24/PZ6':'s','MEA18/PZ12':'^','MDEA24/PZ6':'D'}
SOLV=list(COL);MODELS=['GPR','ANN','XGBoost','RSM','RF']
P=pd.read_csv(f'{OUT}/cv_predictions.csv');pool=pd.read_csv(f'{OUT}/cv_metrics_pooled.csv');sig=1.403
# Methods:
# 1. Five-fold cross-validation per absorbent on the 243 conditions; each model trained on one replicate per condition (fixed random allocation).
# 2. Out-of-fold predictions compared with the replicate-mean efficiency of the held-out conditions.
# 3. Pooled R² and RMSE over the four absorbents are printed in each parity panel.
# 4. Residual band: ±2σe, with σe = 1.40 percentage points, the single-run SD from paired replicates.
fig,axs=plt.subplots(2,5,figsize=(7.2,3.6),gridspec_kw=dict(hspace=0.55,wspace=0.3))
for j,m in enumerate(MODELS):
    g=P[(P.resp=='eta')&(P.model==m)];a=axs[0,j];b=axs[1,j]
    b.axhspan(-2*sig,2*sig,color='#e4e7eb',lw=0,zorder=0)
    for sv in SOLV:
        h=g[g.solvent==sv]
        a.scatter(h.y,h.yhat,s=3.5,marker=MK[sv],color=COL[sv],alpha=0.55,lw=0,label=sv)
        b.scatter(h.yhat,h.yhat-h.y,s=3.5,marker=MK[sv],color=COL[sv],alpha=0.55,lw=0)
    a.plot([0,100],[0,100],color='#1f2933',lw=0.8);b.axhline(0,color='#1f2933',lw=0.7)
    r=pool[(pool.resp=='eta')&(pool.model==m)].iloc[0]
    a.set_title(m);a.text(2,99,f'R² = {r.R2:.3f}\nRMSE = {r.RMSE:.2f}',va='top',fontsize=6.5)
    a.set_xlim(-3,103);a.set_ylim(-3,103);b.set_xlim(-3,103);b.set_ylim(-15,15)
    if j: a.set_yticklabels([]);b.set_yticklabels([])
    a.text(-0.2,1.08,'abcde'[j],transform=a.transAxes,fontweight='bold',fontsize=9);b.text(-0.2,1.08,'fghij'[j],transform=b.transAxes,fontweight='bold',fontsize=9)
axs[0,0].set_ylabel('Predicted η (%)');axs[1,0].set_ylabel('Predicted − measured\n(percentage points)')
axs[0,2].set_xlabel('Measured η, replicate mean (%)');axs[1,2].set_xlabel('Predicted η (%)')
h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=4,bbox_to_anchor=(0.5,-0.06),markerscale=2.5)
fig.savefig(f'../figures/Fig_parity_residual.pdf');fig.savefig(f'../figures/Fig_parity_residual.png');plt.close(fig)
