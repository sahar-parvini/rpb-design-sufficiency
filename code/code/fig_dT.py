import os,sys,numpy as np,warnings; warnings.filterwarnings('ignore')
import p2lib as L
os.makedirs('../results', exist_ok=True); os.makedirs('../figures', exist_ok=True)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':600,'savefig.bbox':'tight','pdf.fonttype':42,'legend.frameon':False,'axes.titlelocation':'left'})
Lg=np.linspace(-1,1,81); grid=np.array([(g,q,n) for g in (-1,0,1) for q in (-1,0,1) for n in (-1,0,1)])
def dT(m):
    out=[]
    for l in Lg:
        Z=np.column_stack([np.full(27,l),grid,np.zeros(27)])
        hi=Z.copy();hi[:,4]=1;lo=Z.copy();lo[:,4]=-1
        out.append(np.mean(m.predict(hi)-m.predict(lo)))
    return np.array(out)
SE=20; res={}
for sv in L.SOLVS:
    X,Y,ym=L.solvent_arrays(sv,'eta'); gi={tuple(p.astype(int)):i for i,p in enumerate(X)}
    D={'FCCD-half':[gi[p] for p in L.fccd(half=True)],'BBD':[gi[p] for p in L.bbd()],'OFAT':[gi[p] for p in L.ofat()]}
    meas=[np.mean(ym[(X[:,0]==l)&(X[:,4]==1)])-np.mean(ym[(X[:,0]==l)&(X[:,4]==-1)]) for l in (-1,0,1)]
    r={'meas':meas}
    R0=np.random.default_rng(1000).integers(0,2,243)
    r['full']=dT(L.fit(X,Y[np.arange(243),R0]))
    for k,idx in D.items():
        cur=[]
        for s in range(SE):
            R=np.random.default_rng(1000+s).integers(0,2,243); idx=np.array(idx)
            cur.append(dT(L.fit(X[idx],Y[idx,R[idx]])))
        r[k]=np.array(cur)
    res[sv]=r; print(sv,'meas',np.round(meas,2),'full L*',flush=True)
np.save('../results/dT.npy',res,allow_pickle=True)
# Methods:
# 1. GPR fitted to one replicate per condition: all 243 conditions (one allocation) or the half-fraction FCCD, BBD and OFAT runs (20 replicate allocations each).
# 2. Temperature effect = mean over the 27 G × QL × N combinations of predicted η(60 °C) − η(40 °C), on 81 lean loadings.
# 3. Points: measured temperature effect from replicate means at the three loadings.
# 4. Bands: 10–90th percentile over the 20 allocations; lines: median.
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
fig.supxlabel('Lean loading (mol mol$^{-1}$)',fontsize=8,y=0.02)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=5,bbox_to_anchor=(0.5,-0.13))
fig.savefig('../figures/Fig_dT.pdf'); fig.savefig('../figures/Fig_dT.png'); plt.close(fig)
for sv in L.SOLVS:
    r=res[sv]
    def cross(y):
        i=np.where(np.diff(np.sign(y))!=0)[0]; return np.round(0.2+0.2*Lg[i],3).tolist()
    print(sv,'full',cross(r['full']),'half',cross(np.median(r['FCCD-half'],0)),'bbd',cross(np.median(r['BBD'],0)),'ofat',cross(np.median(r['OFAT'],0)),
          'ofat dT at 0/0.4',np.round(np.median(r['OFAT'],0)[[0,-1]],1),'half',np.round(np.median(r['FCCD-half'],0)[[0,-1]],1),'meas',np.round(r['meas'],1))
