import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(7.2,2.9))
ax.set_xscale('log'); ax.set_xlim(9,300); ax.set_ylim(-0.45,3.35)
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.set_yticks([]); ax.set_xticks([11,27,41,60,100,150,243]); ax.set_xticklabels(['11','27','41','60','100','150','243'])
ax.set_xlabel('Runs per absorbent (of 243 measured conditions)')
B,O,G,K='#257de0','#f47230','#2b8a3e','#555555'
rows=[(2.5,'Task 1 · Detect the loading–temperature interaction','sign reversal of the temperature effect, both loading extremes'),
      (1.35,'Task 2 · Map a purity threshold','CH$_4$ ≥ 97.5 mol% (dry), ±0.6 mol% noise band excluded'),
      (0.2,'Task 3 · Predict unqueried conditions on the measured grid','common held-out set (post hoc): error within 10% of whole-pool GPR')]
for y,t,s in rows:
    ax.text(9.3,y+0.42,t,fontsize=8.5,fontweight='bold',color='#1f1f1f'); ax.text(9.3,y+0.2,s,fontsize=7,color='#555555')
    ax.axhline(y-0.3,color='#e6e6e6',lw=0.6,zorder=0)
y=2.5
ax.plot(11,y-0.05,'X',ms=8,color='#c92a2a'); ax.text(12.2,y-0.05,'OFAT: missed for all 4',va='center',fontsize=6.8,color='#c92a2a')
ax.plot(27,y-0.05,'D',ms=8,color=G); ax.text(27,y-0.2,'half-fraction FCCD (27): all 4',ha='center',va='top',fontsize=6.8,color=G)
ax.plot([30,100],[y-0.05]*2,color=B,lw=5,solid_capstyle='butt'); ax.text(105,y-0.05,'random: 30–100',va='center',fontsize=6.8,color=B)
y=1.35
ax.plot([27,41],[y-0.05]*2,color=O,lw=5,solid_capstyle='butt'); ax.text(25.5,y-0.05,'level-set AL: 27–41',ha='right',va='center',fontsize=6.8,color=O)
ax.plot([60,243],[y-0.05]*2,color=B,lw=5,solid_capstyle='butt'); ax.text(120,y+0.07,'random: 60–243',ha='center',va='bottom',fontsize=6.8,color=B)
y=0.2
ax.plot(150,y-0.05,'o',ms=8,color=O); ax.text(140,y-0.05,'uncertainty AL: 150',ha='right',va='center',fontsize=6.8,color=O)
ax.annotate('',xy=(240,y-0.05),xytext=(160,y-0.05),arrowprops=dict(arrowstyle='->',color=B,lw=1.4))
ax.text(196,y+0.07,'random: not reached ≤ 150',ha='center',va='bottom',fontsize=6.8,color=B)
fig.suptitle('Replicated 3$^5$ full factorial · 4 amine absorbents · 1944 RPB runs → designs replayed against the measured reference (100 seeds)',fontsize=8.5,x=0.02,ha='left',y=0.99)
fig.tight_layout(rect=(0,0,1,0.96))
fig.savefig('../figures/Graphical_abstract.pdf'); fig.savefig('../figures/Graphical_abstract.png',dpi=300)
