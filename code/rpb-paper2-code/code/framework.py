import os,sys,json,numpy as np,matplotlib
import p2lib as L
exec(open('gen.py').read().split('# ---------------- model icons')[0].split("VARS=")[0])  # rpb(), page, ARW, CSS
src=open('gen.py').read(); exec(src[src.index('def ic(k):'):src.index("MOD=")])
M=json.load(open('../results/minis.json'))
def iso(x,y,z,s=13,cx=30,cy=30): return cx+(x-y)*s*0.87, cy+(x+y)*s*0.5-z*s
def cube(pts,col,extra=''):
    e=''
    C=[(x,y,z) for x in(-1,1) for y in(-1,1) for z in(-1,1)]
    for a in C:
        for b in C:
            if sum(abs(np.array(a)-np.array(b)))==2 and a<b:
                (x1,y1),(x2,y2)=iso(*a),iso(*b); hidden=(a[0]==-1 and b[0]==-1 and a[1]==-1) and False
                e+=f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#8a96a3" stroke-width=".7"/>'
    d=''.join(f'<circle cx="{iso(*p)[0]:.1f}" cy="{iso(*p)[1]:.1f}" r="2.3" fill="{col}" stroke="#fff" stroke-width=".6"/>' for p in pts)
    return f'<svg width="50" height="52" viewBox="0 0 60 62">{extra}{e}{d}</svg>'
ctr=[(0,0,0)]; ax=[(i*s if k==0 else 0, i*s if k==1 else 0, i*s if k==2 else 0) for k in range(3) for i in(1,) for s in(-1,1)]
ax=[(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]
corners=[(x,y,z) for x in(-1,1) for y in(-1,1) for z in(-1,1)]
edges=[p for p in [(x,y,z) for x in(-1,0,1) for y in(-1,0,1) for z in(-1,0,1)] if sorted(map(abs,p))==[0,1,1]]
rng=np.random.default_rng(3); rnd=[tuple(rng.uniform(-1,1,3)) for _ in range(12)]
al=[(np.cos(t)*0.9,np.sin(t)*0.9,0.55-0.5*np.cos(t)) for t in np.linspace(0.2,3,8)]
surf='<path d="M14 26 Q30 16 50 30 L50 40 Q30 28 14 36 Z" fill="#c0621a" opacity=".12"/>'
DES=[('OFAT','11 runs',cube(ctr+ax,'#c0621a')),('Box–Behnken','41 runs',cube(edges+ctr,'#1f7a63')),('Face-centred CCD','27 / 43 runs',cube(corners+ax+ctr,'#1d5fa8')),
     ('D-optimal','21–60 runs',cube(corners[:6]+ax[:3],'#7a3f8f')),('Random','11–243 runs',cube(rnd,'#5b6673')),('Active learning','15–150 runs',cube(al,'#c0621a',surf))]
des=''.join(f'<div style="text-align:center"><div class="tile">{c}</div><div style="font-weight:600;font-size:6.8pt;margin-top:.4mm">{a}</div><div class="small">{b}</div></div>' for a,b,c in DES)
TAB=lambda t,c:f'<div class="tab" style="background:{c}">{t}</div>'
css2='''.frame{position:relative;border:0.5mm solid #2f4d7a;border-radius:2.4mm;padding:6mm 3mm 3mm;background:#fff;box-shadow:0 .6mm 1.8mm rgba(20,30,45,.12)}
.tab{position:absolute;top:-3.4mm;left:4mm;color:#fff;font-weight:650;font-size:8.2pt;padding:1.1mm 3.2mm;border-radius:3mm;box-shadow:0 .4mm 1mm rgba(0,0,0,.18);letter-spacing:.01em}
.plet{position:absolute;right:2.4mm;bottom:1.4mm;font-weight:700;font-size:10pt;color:#2f4d7a}
.tile{background:linear-gradient(180deg,#fbfcfe,#eef2f7);border:.2mm solid #d5dbe2;border-radius:1.4mm;padding:.8mm;display:inline-block}
.mini{background:#fff;border:.2mm solid #d5dbe2;border-radius:1.4mm;padding:1mm;text-align:center}
.mini svg{width:27mm;height:auto}
.mt{font-weight:600;font-size:6.6pt;margin-bottom:.4mm}
.bigarrow{font-size:0}
.row{display:flex;gap:4mm;align-items:stretch}
'''
VARS=[('Lean CO₂ loading, <i>L</i>','0 · 0.2 · 0.4 mol mol⁻¹'),('Gas flow, <i>G</i>','15 · 25 · 35 m³ h⁻¹'),('Liquid flow, <i>Q</i><sub>L</sub>','0.1 · 0.2 · 0.3 m³ h⁻¹'),('Rotor speed, <i>N</i>','400 · 700 · 1000 rpm'),('Feed temperature, <i>T</i>','40 · 50 · 60 °C')]
chips=''.join(f'<div class="chip" style="padding:.6mm 1.4mm;margin-bottom:.7mm;display:block"><div style="font-weight:600;font-size:6.7pt">{a}</div><div class="lv">{b}</div></div>' for a,b in VARS)
A=f'''<div class="frame" style="width:92mm">{TAB('Experimental data acquisition','#1d5fa8')}
<div style="display:flex;gap:2.5mm"><div style="width:44mm">{rpb().replace('viewBox="0 0 236 128"','viewBox="0 0 128 128"')}
<div class="small" style="text-align:center;margin-top:.6mm">Laboratory RPB, ITU<br>4 aqueous amines; 30 vol% CO₂ in CH₄</div></div>
<div style="flex:1"><div class="mt" style="color:#1d5fa8">Five variables × 3 levels</div>{chips}
<div style="display:flex;align-items:center;gap:1.5mm;margin-top:1.2mm"><svg width="26" height="20" viewBox="0 0 26 20"><rect x="1" y="3" width="16" height="15" rx="1.5" fill="#eaf1f9" stroke="#1d5fa8" stroke-width=".8"/><rect x="7" y="1" width="16" height="15" rx="1.5" fill="#fff" stroke="#1d5fa8" stroke-width=".8"/><path d="M9 5h12M9 8h12M9 11h12M9 14h8" stroke="#1d5fa8" stroke-width=".6"/></svg>
<div><b>3<sup>5</sup> × 2 replicates × 4</b><div class="small">noise σ<sub>e</sub> = 1.40 points</div></div></div></div></div><div class="plet">a</div></div>'''
B=f'''<div class="frame" style="width:78mm">{TAB('Experimental-design strategies','#c0621a')}
<div class="small" style="margin-bottom:1.4mm">Each strategy selects a subset of the 243 measured conditions (shown as three-factor projections).</div>
<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:1.6mm 1mm">{des}</div><div class="plet">b</div></div>'''
# panel c: replay + models
mod=''.join(f'<div style="display:flex;align-items:center;gap:1mm;margin-bottom:.7mm">{ic(k)}<span style="font-size:6.4pt">{t}</span></div>' for k,t in [('gpr','GPR'),('rsm','RSM'),('ann','ANN'),('xgb','XGBoost'),('rf','RF')])
steps=[('1','Select runs','design or acquisition rule'),('2','Draw one replicate','per selected condition'),('3','Fit surrogate','GPR; 5 families in Fig. S1'),('4','Score vs reference','grid · held-out set')]
loop='<div class="mt">Replay loop · 100 seeds × 4</div>'+''.join(f'<div style="display:flex;gap:1.3mm;align-items:center;margin-bottom:.9mm"><div class="badge" style="background:#2f4d7a;width:4.4mm;height:4.4mm;font-size:6pt">{n}</div><div><div style="font-weight:600;font-size:6.6pt">{a}</div><div class="small" style="font-size:5.8pt">{b}</div></div></div>' for n,a,b in steps)+'<div class="small" style="font-size:5.8pt;color:#c0621a;font-style:italic">active learning: 4 → 1, one run at a time</div>'
mos=''
win=np.load('../results/dT.npy',allow_pickle=True)  # placeholder to ensure files exist
minis=f'''<div class="mini"><div class="mt">Parity, cross-validated</div>{M['parity']}<div class="small" style="font-size:5.6pt">RMSE 1.38 points ≈ 1.4 × noise floor</div></div>
<div class="mini"><div class="mt">SHAP importance</div>{M['shap']}<div class="small" style="font-size:5.6pt"><b style="color:#18212b">■</b> full factorial &nbsp;<b style="color:#c0621a">■</b> OFAT</div></div>
<div class="mini"><div class="mt">Temperature effect</div>{M['dT']}<div class="small" style="font-size:5.6pt">— full factorial &nbsp;<span style="color:#c0621a">– – OFAT</span> &nbsp;○ measured</div></div>'''
OBJ=[('O1','Qualitative behaviour','T-effect reversal, L*, rankings'),('O2','Biomethane window','CH₄ ≥ 97.5 mol%, ±0.6 band'),('O3','Prediction accuracy','RMSE vs replicate noise'),('','Validity boundary','withheld edge level')]
objs=''.join(f'<div style="display:flex;gap:1.4mm;align-items:center;margin-bottom:1.1mm"><div class="badge b-plum" style="width:5mm;height:5mm;font-size:5.8pt;{"background:#8a96a3" if not k else ""}">{k or "V"}</div><div><div style="font-weight:600;font-size:6.8pt">{a}</div><div class="small">{b}</div></div></div>' for k,a,b in OBJ)
C=f'''<div class="frame" style="width:100%">{TAB('Replay benchmark, surrogate models and analysis','#2f4d7a')}
<div style="display:flex;gap:2.4mm;align-items:center">
<div style="width:34mm">{loop}</div>
<div style="width:25mm"><div class="mt">Surrogates</div>{mod}</div>
<div style="display:flex;gap:1.6mm">{minis}</div>
<div style="width:46mm;border-left:.3mm dashed #c5ccd5;padding-left:2mm"><div class="mt">Scored objectives</div>{objs}<div style="margin-top:1mm;padding:1mm 1.4mm;border-radius:1.2mm;background:#f4edf6;font-size:6.6pt"><b>Runs required</b>: criterion met in ≥ 90% of seeds</div></div>
</div><div class="plet">c</div></div>'''
HA='<div style="display:flex;align-items:center"><svg width="30" height="22" viewBox="0 0 30 22"><path d="M2 7h16V2l10 9-10 9v-5H2z" fill="#8a96a3"/></svg></div>'
VA='<div style="display:flex;justify-content:center;height:7mm"><svg width="22" height="26" viewBox="0 0 22 26"><path d="M7 1h8v14h6L11 25 1 15h6z" fill="#8a96a3"/></svg></div>'
body=f'<div class="fig" style="flex-direction:column;gap:0;padding:5mm 2mm 3mm"><div class="row">{A}{HA}{B}</div>{VA}{C}</div>'
html=page(body,130).replace('</style>',css2+'</style>')
open('framework.html','w').write(html)
