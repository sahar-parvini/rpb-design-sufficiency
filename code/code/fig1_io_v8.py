import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, FancyArrowPatch
plt.rcParams.update({'font.family':'Liberation Sans','font.size':7.5,'pdf.fonttype':42,'savefig.dpi':600,'mathtext.default':'regular'})
W,H=7.2,3.55; fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,144); ax.set_ylim(0,71); ax.axis('off')
INK='#1f2933'; GREY='#6b7280'
C=dict(inp=('#e8f0fd','#2a6fdb'),mod=('#fff1e6','#e8590c'),out=('#e9f6ec','#2b8a3e'),obj=('#f5ecfa','#9c36b5'))
def box(x,y,w,h,key,r=1.6,lw=0.9,fc=None):
    f,e=C[key]; ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc or f,ec=e,lw=lw))
def head(x,y,t,key): ax.text(x,y,t,ha='center',va='center',fontsize=8.5,fontweight='bold',color=C[key][1])
def chevron(x,y,key,s=1.0):
    e=C[key][1]; ax.add_patch(Polygon([[x,y+3*s],[x+3.2*s,y],[x,y-3*s],[x+1.3*s,y]],closed=True,fc=e,ec='none',alpha=0.85))
# ---- column 1: inputs
box(2,4,38,61,'inp'); head(21,61.5,'INPUTS','inp')
ax.text(21,57.6,'five operating variables, coded −1, 0, +1',ha='center',fontsize=6.8,color=GREY)
rows=[('Lean CO$_2$ loading, L','0 · 0.2 · 0.4 mol mol$^{-1}$'),('Gas flow rate, G','15 · 25 · 35 m$^3$ h$^{-1}$'),
      ('Liquid flow rate, Q$_L$','0.1 · 0.2 · 0.3 m$^3$ h$^{-1}$'),('Rotor speed, N','400 · 700 · 1000 rpm'),('Feed temperature, T','40 · 50 · 60 °C')]
for i,(a,b) in enumerate(rows):
    y=51.5-i*8.7
    ax.add_patch(FancyBboxPatch((4.5,y-3.3),33,7.0,boxstyle='round,pad=0,rounding_size=1.2',fc='white',ec='#b9cdf3',lw=0.7))
    for k in range(3): ax.add_patch(Circle((8.2+k*2.4,y),0.75,fc=C['inp'][1],alpha=0.35+0.3*k,ec='none'))
    ax.text(15.5,y+1.3,a,va='center',fontsize=7.4,color=INK); ax.text(15.5,y-1.6,b,va='center',fontsize=6.6,color=GREY)
ax.text(21,8.0,'× 4 absorbents, one model each\nMEA30 · MEA24/PZ6\nMEA18/PZ12 · MDEA24/PZ6',ha='center',va='center',fontsize=6.2,color=GREY,linespacing=1.35)
chevron(41.2,35,'inp')
# ---- column 2: models
box(46,4,46,61,'mod'); head(69,61.5,'SURROGATE MODELS','mod')
ax.text(69,57.6,'trained on runs chosen by each design',ha='center',fontsize=6.8,color=GREY)
tiles=[(48.5,30,'GPR','mean ± 2s'),(70,30,'Quadratic RSM','21-term quadratic'),
       (48.5,7,'ANN ensemble','3 × MLP (32, 16)'),(70,7,'XGBoost · RF','tree ensembles')]
for (x,y,t,s) in tiles:
    ax.add_patch(FancyBboxPatch((x,y),19.5,21,boxstyle='round,pad=0,rounding_size=1.2',fc='white',ec='#f6b98f',lw=0.7))
    ax.text(x+9.75,y+18.2,t,ha='center',fontsize=7.4,fontweight='bold',color=INK); ax.text(x+9.75,y+2.2,s,ha='center',fontsize=5.9,color=GREY)
e=C['mod'][1]
# GPR glyph
xs=np.linspace(51,66,60); mu=40+3.2*np.sin((xs-51)/2.6); sd=0.6+0.9*np.abs(np.sin((xs-51)/4))
ax.fill_between(xs,mu-2*sd,mu+2*sd,color=e,alpha=0.18,lw=0); ax.plot(xs,mu,color=e,lw=1.1)
for xp in [52.5,56,60.5,64.5]: ax.plot(xp,40+3.2*np.sin((xp-51)/2.6),'o',ms=2.2,color=INK)
# RSM glyph: contour ellipses
th=np.linspace(0,2*np.pi,80)
for r in [1.5,3,4.5]: ax.plot(79.75+1.6*r*np.cos(th),40+0.9*r*np.sin(th),color=e,lw=0.8,alpha=0.4+0.12*r)
ax.plot(79.75,40,'o',ms=2.2,color=INK)
# ANN glyph
L1=[(52,21),(52,17.5),(52,14),(52,10.5)][:0]
lay=[[ (52.5,11.6+i*2.4) for i in range(5)],[ (57.8,12.8+i*2.4) for i in range(4)],[ (62.8,15.2+i*2.4) for i in range(2)],[(66.3,16.4)]]
for a,b in zip(lay[:-1],lay[1:]):
    for p in a:
        for q in b: ax.plot([p[0],q[0]],[p[1],q[1]],color=e,lw=0.35,alpha=0.5)
for l in lay:
    for p in l: ax.add_patch(Circle(p,0.7,fc='white',ec=e,lw=0.8))
# trees glyph
def tree(x0,y0,s,c):
    pts=[(x0,y0+6*s),(x0-2.2*s,y0+3*s),(x0+2.2*s,y0+3*s),(x0-3.3*s,y0),(x0-1.1*s,y0),(x0+1.1*s,y0),(x0+3.3*s,y0)]
    for a,b in [(0,1),(0,2),(1,3),(1,4),(2,5),(2,6)]: ax.plot([pts[a][0],pts[b][0]],[pts[a][1],pts[b][1]],color=c,lw=0.7)
    for i,p in enumerate(pts): ax.add_patch(Circle(p,0.55*s+0.15,fc=c if i==0 else 'white',ec=c,lw=0.7))
for k,(dx,a) in enumerate([(-4.4,0.5),(4.4,1.0)]): tree(79.75+dx,11.5,0.85,matplotlib.colors.to_rgba(e,a))
chevron(93.2,35,'mod')
# ---- column 3: outputs
box(98,31,44,34,'out'); head(120,61.5,'OUTPUTS','out')
outs=[('η','CO$_2$ removal efficiency (%)'),('ln K$_G$a','mass-transfer coefficient'),('CH$_4$','outlet purity, dry (mol%)')]
for i,(s,t) in enumerate(outs):
    y=53.2-i*8.4
    ax.add_patch(FancyBboxPatch((100.5,y-3.3),39,6.8,boxstyle='round,pad=0,rounding_size=1.2',fc='white',ec='#a9dcb5',lw=0.7))
    ax.text(103,y,s,va='center',fontsize=8,fontweight='bold',color=C['out'][1]); ax.text(113,y,t,va='center',fontsize=6.6,color=INK)
# ---- objectives
box(98,4,44,22.5,'obj'); head(120,23.0,'ENGINEERING OBJECTIVES','obj')
objs=[('O1','qualitative process behaviour'),('O2','biomethane window, CH$_4$ ≥ 97.5 mol%'),('O3','accuracy relative to replicate noise')]
for i,(k,t) in enumerate(objs):
    y=17.8-i*5.0; ax.add_patch(Circle((102.6,y),1.9,fc=C['obj'][1],ec='none')); ax.text(102.6,y,k,ha='center',va='center',fontsize=6.4,color='white',fontweight='bold')
    ax.text(105.6,y,t,va='center',fontsize=6.5,color=INK)
ax.add_patch(FancyArrowPatch((120,30.8),(120,26.7),arrowstyle='-|>',mutation_scale=7,color=GREY,lw=0.8))
# Methods:
# 1. Schematic only; contents restate the model inputs (Table 3), outputs (Table 4) and models (Table 6) of the manuscript.
import os; os.makedirs('../figures',exist_ok=True); fig.savefig('../figures/Fig1_framework_v8.pdf'); fig.savefig('../figures/Fig1_framework_v8.png',dpi=400)
