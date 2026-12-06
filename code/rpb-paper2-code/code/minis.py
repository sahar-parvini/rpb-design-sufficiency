"""Small real-data plots as inline SVG for the framework figure."""
import os,sys,io,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
import p2lib as L
os.makedirs('../results', exist_ok=True); os.makedirs('../figures', exist_ok=True)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Inter','font.size':6,'axes.linewidth':0.6,'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2,'ytick.major.size':2,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'path','xtick.labelsize':5.5,'ytick.labelsize':5.5,'axes.labelsize':6})
def svg(fig):
    b=io.StringIO(); fig.savefig(b,format='svg',transparent=True,bbox_inches='tight',pad_inches=0.01); plt.close(fig)
    s=b.getvalue(); return s[s.index('<svg'):]
OUT={}
P=pd.read_csv('../results/cv_predictions.csv'); g=P[(P.resp=='eta')&(P.model=='GPR')]
fig,ax=plt.subplots(figsize=(1.25,1.15)); ax.scatter(g.y,g.yhat,s=1.6,c='#1d5fa8',alpha=.5,lw=0); ax.plot([0,100],[0,100],c='#18212b',lw=.7)
ax.set_xlabel('Measured η (%)'); ax.set_ylabel('Predicted η (%)'); ax.set_xticks([0,50,100]); ax.set_yticks([0,50,100]); ax.text(3,92,'GPR, R² = 0.998',fontsize=5.3)
OUT['parity']=svg(fig)
S=pd.read_csv('../results/shap_mean_abs.csv'); s=S[(S.solvent=='MEA30')]
FN=['Lean loading','Gas flow','Liquid flow','Temperature','Rotor speed']
fig,ax=plt.subplots(figsize=(1.35,1.05)); y=np.arange(5)[::-1]
for k,(d,c) in enumerate([('Full factorial (243)','#18212b'),('OFAT (11)','#c0621a')]):
    v=s[s.design==d].set_index('factor').loc[FN].mean_abs.values; ax.barh(y+(0.2 if k==0 else -0.2),v,height=0.38,color=c)
ax.set_yticks(y); ax.set_yticklabels(['L','G','Q$_L$','T','N']); ax.set_xlabel('mean |SHAP| (points)')
OUT['shap']=svg(fig)
r=np.load('../results/dT.npy',allow_pickle=True).item()['MEA30']; xl=np.linspace(0,0.4,81)
fig,ax=plt.subplots(figsize=(1.35,1.05)); ax.axhline(0,c='#9aa5b1',lw=.5); ax.plot(xl,r['full'],c='#18212b',lw=1.1); ax.plot(xl,np.median(r['OFAT'],0),c='#c0621a',lw=.9,ls='--'); ax.plot([0,.2,.4],r['meas'],'o',ms=2.6,mfc='white',mec='#18212b',mew=.7)
ax.set_xlabel('Lean loading'); ax.set_ylabel('Δη$_T$ (points)'); ax.set_xticks([0,.2,.4])
OUT['dT']=svg(fig)
import json; json.dump(OUT,open('../results/minis.json','w'))
print({k:len(v) for k,v in OUT.items()})
