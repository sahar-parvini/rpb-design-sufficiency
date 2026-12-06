import os,sys,numpy as np,warnings; warnings.filterwarnings('ignore')
import p2lib as L
os.makedirs('../results', exist_ok=True); os.makedirs('../figures', exist_ok=True)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':600,'savefig.bbox':'tight','pdf.fonttype':42,'legend.frameon':False,'axes.titlelocation':'left'})
Lg=np.linspace(-1,1,81)
res=np.load('../results/dT.npy',allow_pickle=True).item()
C={'FCCD-half':'#1d5fa8','BBD':'#1f7a63','OFAT':'#c0621a'}; LAB={'FCCD-half':'Half-FCCD, 27 runs','BBD':'BBD, 41 runs','OFAT':'OFAT, 11 runs'}
fig,axs=plt.subplots(1,4,figsize=(7.2,2.25),sharey=True)
xl=0.2+0.2*Lg
for ax,sv,let in zip(axs,L.SOLVS,'abcd'):
    r=res[sv]; ax.axhline(0,color='#9aa5b1',lw=0.6)
    ax.plot(xl,r['full'],color='#18212b',lw=1.6,label='Full factorial, 243 runs',zorder=5)
    for k in ('FCCD-half','BBD','OFAT'):
        a=r[k]; ax.fill_between(xl,np.percentile(a,10,0),np.percentile(a,90,0),color=C[k],alpha=0.15,lw=0)
        ax.plot(xl,np.median(a,0),color=C[k],lw=1.1,ls='--' if k=='OFAT' else '-',label=LAB[k])
    ax.plot([0,0.2,0.4],r['meas'],'o',ms=4.5,mfc='white',mec='#18212b',mew=1.1,zorder=6,label='Measured')
    ax.set_title(sv); ax.text(-0.13,1.06,let,transform=ax.transAxes,fontweight='bold',fontsize=9)
    ax.set_xlim(-0.01,0.41); ax.set_xticks([0,0.1,0.2,0.3,0.4])
axs[0].set_ylabel('Δη$_T$ = η(60 °C) − η(40 °C)\n(percentage points)')
fig.supxlabel('Lean loading (mol mol$^{-1}$)',fontsize=8,y=-0.06)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=5,bbox_to_anchor=(0.5,-0.2))
fig.savefig('../figures/Fig_dT.pdf'); fig.savefig('../figures/Fig_dT.png'); plt.close(fig)
for sv in L.SOLVS:
    r=res[sv]
    def cross(y):
        i=np.where(np.diff(np.sign(y))!=0)[0]; return np.round(0.2+0.2*Lg[i],3).tolist()
    print(sv,'full',cross(r['full']),'half',cross(np.median(r['FCCD-half'],0)),'bbd',cross(np.median(r['BBD'],0)),'ofat',cross(np.median(r['OFAT'],0)),
          'ofat dT at 0/0.4',np.round(np.median(r['OFAT'],0)[[0,-1]],1),'half',np.round(np.median(r['FCCD-half'],0)[[0,-1]],1),'meas',np.round(r['meas'],1))
