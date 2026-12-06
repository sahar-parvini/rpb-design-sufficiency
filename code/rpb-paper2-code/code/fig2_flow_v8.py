import os,sys,numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Arc, Polygon
import p2lib as L
plt.rcParams.update({'font.family':'Liberation Sans','font.size':7.5,'pdf.fonttype':42,'mathtext.default':'regular'})
fig=plt.figure(figsize=(7.2,3.7)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,144); ax.set_ylim(0,74); ax.axis('off')
INK='#1f2933'; GREY='#6b7280'; BLUE='#2a6fdb'; ORA='#e8590c'; GRN='#2b8a3e'; PUR='#9c36b5'
def card(x,y,w,h,ec,fc,r=1.8,lw=0.9,ls='-'): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=lw,ls=ls))
def tag(x,y,letter,title,c):
    ax.add_patch(Circle((x,y),2.3,fc=c,ec='none')); ax.text(x,y,letter,ha='center',va='center',color='white',fontweight='bold',fontsize=8)
    ax.text(x+3.6,y,title,va='center',fontsize=8.5,fontweight='bold',color=c)
# ---------- A. reference
card(2,4,40,66,BLUE,'#f3f7fe'); tag(6.5,65,'A','Experimental reference',BLUE)
X,Y,ym=L.solvent_arrays('MEA30','eta'); M=np.zeros((9,27))
for i,x in enumerate(X.astype(int)+1): M[x[0]*3+x[4], x[1]*9+x[2]*3+x[3]]=ym[i]
axm=fig.add_axes([6/144,38/74,32/144,17/74]); axm.imshow(M,cmap='viridis',vmin=0,vmax=100,aspect='auto',interpolation='nearest')
for k in (3,6): axm.axhline(k-0.5,color='white',lw=0.8)
for k in (9,18): axm.axvline(k-0.5,color='white',lw=0.8)
axm.set_xticks([]); axm.set_yticks([]); [s.set_visible(False) for s in axm.spines.values()]
ax.text(22,58.6,'3$^5$ full factorial, measured twice',ha='center',fontsize=7.2,color=INK)
ax.text(22,35.6,'MEA30, measured η (0–100%), 243 conditions;\nrows L × T, columns G × Q$_L$ × N',ha='center',va='top',fontsize=6.0,color=GREY,linespacing=1.3)
items=[('972 conditions × 2 replicates','4 absorbents × 243 conditions; 1944 runs'),('noise of one run from paired replicates','σ$_e$ = 1.40 points (η); floor σ$_e$/√2'),('reference conclusions from all data','T-effect reversal, L*, rankings, CH$_4$ window')]
for i,(a,b) in enumerate(items):
    y=24.5-i*7.2; ax.plot(5.2,y+0.9,'o',ms=3,color=BLUE); ax.text(7.2,y+0.9,a,va='center',fontsize=6.6,color=INK); ax.text(7.2,y-1.6,b,va='center',fontsize=6.2,color=GREY)
# ---------- B. replay loop
card(47,4,52,66,ORA,'#fff8f2'); tag(51.5,65,'B','Replay loop',ORA)
ax.text(73,60.0,'per absorbent × 100 seeds',ha='center',fontsize=6.6,color=GREY)
cx,cy,R=73,31,11.5
nodes=[(90,'1','Select runs','OFAT · FCCD · BBD\nD-optimal · random · AL'),(0,'2','Draw one replicate','per seed'),(270,'3','Fit surrogate','GPR (RSM, ANN,\nXGBoost, RF)'),(180,'4','Score vs reference','O1 · O2 · O3')]
pos={}
for ang,n,t,sub in nodes:
    a=np.deg2rad(ang); x,y=cx+R*np.cos(a),cy+R*np.sin(a); pos[n]=(x,y)
# arcs (clockwise 90->0->270->180->90)
for a0 in (90,0,-90,-180):
    a1=a0-90; th=np.deg2rad(np.linspace(a0-14,a1+14,40)); xs,ys=cx+R*np.cos(th),cy+R*np.sin(th)
    ax.plot(xs,ys,color=ORA,lw=1.3,alpha=0.8)
    ax.add_patch(FancyArrowPatch((xs[-3],ys[-3]),(xs[-1],ys[-1]),arrowstyle='-|>',mutation_scale=8,color=ORA,lw=0))
for ang,n,t,sub in nodes:
    x,y=pos[n]; ax.add_patch(Circle((x,y),3.2,fc='white',ec=ORA,lw=1.3)); ax.text(x,y,n,ha='center',va='center',fontsize=8.5,fontweight='bold',color=ORA)
lab={'1':(cx,cy+R+4.2,'center','bottom'),'2':(cx+R+4.0,cy,'left','center'),'3':(cx,cy-R-4.2,'center','top'),'4':(cx-R-4.0,cy,'right','center')}
for ang,n,t,sub in nodes:
    x,y,ha,va=lab[n]
    if n=='1': ax.text(x,y+5.4,t,ha='center',va='bottom',fontsize=7.2,fontweight='bold',color=INK); ax.text(x,y,sub,ha='center',va='bottom',fontsize=6.0,color=GREY,linespacing=1.2)
    if n=='3': ax.text(x,y,t,ha='center',va='top',fontsize=7.2,fontweight='bold',color=INK); ax.text(x,y-3.2,sub,ha='center',va='top',fontsize=6.0,color=GREY,linespacing=1.2)
    if n=='2': ax.text(x,y+1.5,'Draw one\nreplicate',ha='left',va='center',fontsize=7.2,fontweight='bold',color=INK,linespacing=1.1); ax.text(x,y-3.6,sub,ha='left',va='center',fontsize=6.0,color=GREY)
    if n=='4': ax.text(x,y+1.5,'Score vs\nreference',ha='right',va='center',fontsize=7.2,fontweight='bold',color=INK,linespacing=1.1); ax.text(x,y-3.6,sub,ha='right',va='center',fontsize=6.0,color=GREY)
ax.text(cx,cy+1.4,'active learning:',ha='center',fontsize=6.2,color=ORA,style='italic'); ax.text(cx,cy-1.9,'add one run',ha='center',fontsize=6.2,color=ORA,style='italic')
# ---------- C. decision
card(104,30,38,40,GRN,'#f2faf4'); tag(108.5,65,'C','Sufficiency',GRN)
ax.text(123,57.8,'criterion met in ≥ 90% of seeds\nat a budget and every larger one',ha='center',va='center',fontsize=6.6,color=INK,linespacing=1.3)
# mini bars: runs required per objective (schematic, no data)
ax.text(123,50.5,'→ runs required per objective',ha='center',fontsize=6.6,color=GREY,style='italic')
objs=[('O1','qualitative behaviour'),('O2','biomethane window'),('O3','prediction accuracy')]
for i,(k,t) in enumerate(objs):
    y=44.5-i*5.0; ax.add_patch(Circle((108.8,y),1.9,fc=PUR,ec='none')); ax.text(108.8,y,k,ha='center',va='center',color='white',fontsize=6.3,fontweight='bold'); ax.text(111.8,y,t,va='center',fontsize=6.6,color=INK)
card(104,4,38,22,'#6741d9','#f4f1fd',ls=(0,(3,2))); tag(108.5,21.4,'D','Boundary of validity','#6741d9')
ax.text(123,12.5,'withhold one edge level (81 conditions),\ntrain on the other 162,\npredict the withheld level',ha='center',va='center',fontsize=6.5,color=INK,linespacing=1.3)
# connectors
for (x0,x1,y,c) in [(42.2,46.6,47,BLUE),(99.2,103.6,47,ORA)]:
    ax.add_patch(FancyArrowPatch((x0,y),(x1,y),arrowstyle='-|>',mutation_scale=10,color=c,lw=1.4))
ax.add_patch(FancyArrowPatch((22,4),(22,1.6),arrowstyle='-',color='#6741d9',lw=0))
ax.plot([22,22,123,123],[4,1.6,1.6,4],color='#6741d9',lw=1.0,ls=(0,(3,2)))
import os; os.makedirs('../figures',exist_ok=True); fig.savefig('../figures/Fig2_workflow_v8.pdf'); fig.savefig('../figures/Fig2_workflow_v8.png',dpi=400)
