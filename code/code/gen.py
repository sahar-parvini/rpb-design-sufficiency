import os,sys,numpy as np
import p2lib as L
import matplotlib; from matplotlib import cm
CSS=open('common.css').read()
def page(body,h): return f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}\n@page{{size:183mm {h}mm}}</style></head><body>{body}</body></html>'
ARW=lambda c:f'<div class="arrow"><svg width="13" height="40" viewBox="0 0 13 40"><path d="M2 8 L11 20 L2 32" fill="none" stroke="{c}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" opacity=".85"/></svg></div>'
# ---------------- RPB drawing (top view)
def rpb():
    s='''<svg width="100%" viewBox="0 0 236 128">
<defs>
 <pattern id="mesh" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0 L0 5 M0 0 L5 0" stroke="#9fb3c8" stroke-width="0.7"/></pattern>
 <radialGradient id="cas" cx="50%" cy="45%" r="60%"><stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#e9eef4"/></radialGradient>
 <marker id="ab" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0 L6 3 L0 6 z" fill="#1d5fa8"/></marker>
 <marker id="aa" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0 L6 3 L0 6 z" fill="#c0621a"/></marker>
 <filter id="sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.2" stdDeviation="1.6" flood-color="#1a2633" flood-opacity=".18"/></filter>
</defs>
<circle cx="64" cy="64" r="58" fill="url(#cas)" stroke="#7c8a99" stroke-width="1.6" filter="url(#sh)"/>
<circle cx="64" cy="64" r="47" fill="url(#mesh)" stroke="#6f8296" stroke-width="1"/>
<circle cx="64" cy="64" r="47" fill="#dce6f1" opacity=".35"/>
<circle cx="64" cy="64" r="17" fill="#fff" stroke="#6f8296" stroke-width="1"/>
<circle cx="64" cy="64" r="5.5" fill="#3b4652"/>
<circle cx="64" cy="64" r="2" fill="#aab4bf"/>'''
    for a in np.deg2rad(np.arange(0,360,45)+22.5):
        x0,y0,x1,y1=64+19*np.cos(a),64+19*np.sin(a),64+33*np.cos(a),64+33*np.sin(a)
        s+=f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#1d5fa8" stroke-width="1.5" marker-end="url(#ab)"/>'
    for a0 in np.arange(0,360,90):
        th=np.deg2rad(np.linspace(a0,a0+70,20)); r=np.linspace(55,37,20)
        pts=' '.join(f'{64+ri*np.cos(t):.1f},{64+ri*np.sin(t):.1f}' for ri,t in zip(r,th))
        s+=f'<polyline points="{pts}" fill="none" stroke="#c0621a" stroke-width="1.4" marker-end="url(#aa)"/>'
    # rotation arrow
    s+='<path d="M 104 20 A 58 58 0 0 1 118 40" fill="none" stroke="#3b4652" stroke-width="1" marker-end="url(#ak)"/>'
    s+='<defs><marker id="ak" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0 L6 3 L0 6 z" fill="#3b4652"/></marker></defs><text x="113" y="19" font-size="7" fill="#3b4652" font-style="italic">N</text>'
    # legend
    L=[('#c0621a','Simulated biogas','30 vol% CO₂ in CH₄, inward'),('#1d5fa8','Lean amine','fed at the eye, outward'),('mesh','Wire-mesh packing','annular rotor, 3.41 L')]
    y=22
    for c,a,b in L:
        if c=='mesh': s+=f'<rect x="132" y="{y-5}" width="11" height="8" fill="url(#mesh)" stroke="#6f8296" stroke-width=".7" rx="1"/>'
        else: s+=f'<line x1="131" y1="{y}" x2="143" y2="{y}" stroke="{c}" stroke-width="1.6" marker-end="url({"#aa" if c=="#c0621a" else "#ab"})"/>'
        s+=f'<text x="148" y="{y}" font-size="7.4" font-weight="600" fill="#18212b">{a}</text><text x="148" y="{y+8.5}" font-size="6.4" fill="#5b6673">{b}</text>'
        y+=29
    s+='</svg>'
    return s
VARS=[('Lean CO₂ loading','L','0 · 0.2 · 0.4 mol mol⁻¹'),('Gas flow rate','G','15 · 25 · 35 m³ h⁻¹'),('Liquid flow rate','Q<sub>L</sub>','0.1 · 0.2 · 0.3 m³ h⁻¹'),('Rotor speed','N','400 · 700 · 1000 rpm'),('Absorbent temperature','T','40 · 50 · 60 °C')]
chips=''.join(f'<div class="chip"><span><b>{a}</b>, <i>{b}</i></span><span class="lv">{c}</span></div>' for a,b,c in VARS)
A=f'''<div class="panel p-blue" style="width:66mm"><div class="hd"><div class="badge b-blue">a</div><div><div class="ttl c-blue">Experiments in the RPB</div><div class="sub">4 aqueous amines · replicated 3<sup>5</sup> factorial</div></div></div>
{rpb()}<div style="height:1.2mm"></div><div class="small" style="margin-bottom:.8mm;font-weight:600;color:#1d5fa8;letter-spacing:.04em">MODEL INPUTS · coded −1, 0, +1</div>{chips}</div>'''
# ---------------- model icons
def ic(k):
    c='#c0621a'
    if k=='gpr': return f'<svg width="34" height="20" viewBox="0 0 34 20"><path d="M2 12 C8 2,12 2,17 9 S27 18,32 7 L32 12 C27 22,20 15,17 14 S8 7,2 16Z" fill="{c}" opacity=".18"/><path d="M2 14 C8 4,12 4,17 11.5 S27 19,32 9.5" fill="none" stroke="{c}" stroke-width="1.5"/><circle cx="6" cy="9.3" r="1.5" fill="#18212b"/><circle cx="17" cy="11.5" r="1.5" fill="#18212b"/><circle cx="28" cy="13.3" r="1.5" fill="#18212b"/></svg>'
    if k=='rsm': return f'<svg width="34" height="20" viewBox="0 0 34 20"><ellipse cx="17" cy="10" rx="14" ry="8" fill="none" stroke="{c}" stroke-width="1" opacity=".5"/><ellipse cx="17" cy="10" rx="9" ry="5" fill="none" stroke="{c}" stroke-width="1.1" opacity=".75"/><ellipse cx="17" cy="10" rx="4" ry="2.3" fill="{c}" opacity=".9"/></svg>'
    if k=='ann':
        P=[[(4,4),(4,10),(4,16)],[(15,2.5),(15,7.5),(15,12.5),(15,17.5)],[(25,6),(25,14)],[(31,10)]]
        e=''.join(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="{c}" stroke-width=".45" opacity=".55"/>' for l1,l2 in zip(P,P[1:]) for a in l1 for b in l2)
        n=''.join(f'<circle cx="{x}" cy="{y}" r="1.7" fill="#fff" stroke="{c}" stroke-width="1"/>' for l in P for x,y in l)
        return f'<svg width="34" height="20" viewBox="0 0 34 20">{e}{n}</svg>'
    def tree(x,op,fill):
        return f'<g opacity="{op}"><path d="M{x} 3 L{x-4} 10 M{x} 3 L{x+4} 10 M{x-4} 10 L{x-6} 17 M{x-4} 10 L{x-2} 17 M{x+4} 10 L{x+2} 17 M{x+4} 10 L{x+6} 17" stroke="{c}" stroke-width=".9" fill="none"/><circle cx="{x}" cy="3" r="1.6" fill="{fill}" stroke="{c}" stroke-width=".9"/>'+''.join(f'<circle cx="{x+d}" cy="17" r="1.1" fill="#fff" stroke="{c}" stroke-width=".8"/>' for d in (-6,-2,2,6))+'</g>'
    if k=='xgb': return f'<svg width="34" height="20" viewBox="0 0 34 20">{tree(7,.45,"#fff")}<text x="13.6" y="12" font-size="6" fill="{c}">+</text>{tree(25,1,c)}</svg>'
    if k=='rf': return f'<svg width="34" height="20" viewBox="0 0 34 20">{tree(7,1,c)}{tree(17,1,c)}{tree(27,1,c)}</svg>'
MOD=[('gpr','Gaussian process (GPR)','mean and predictive uncertainty'),('rsm','Quadratic RSM','21 terms; classical-design model'),('ann','Neural network (ANN)','ensemble of 3 MLPs (32, 16)'),('xgb','XGBoost','300 boosted trees, depth 3'),('rf','Random forest','300 trees, minimum leaf 2')]
mods=''.join(f'<div style="display:flex;align-items:center;gap:2mm;border-radius:1.4mm;padding:1.25mm 1.6mm;margin-bottom:1.25mm;background:linear-gradient(180deg,#fffdfb,#fbf3ec);border:.2mm solid #f0dccb">{ic(k)}<div><div style="font-weight:600">{a}</div><div class="small">{b}</div></div></div>' for k,a,b in MOD)
B=f'''<div class="panel p-amber" style="width:56mm"><div class="hd"><div class="badge b-amber">b</div><div><div class="ttl c-amber">Surrogate models</div><div class="sub">one per absorbent and response</div></div></div>
<div class="small" style="margin:0 0 1.6mm">Trained on the runs selected by each experimental design (OFAT, BBD, FCCD, D-optimal, random, active learning).</div>{mods}</div>'''
OUT=[('η','CO₂ removal','%'),('ln K<sub>G</sub>a','mass-transfer coefficient','s⁻¹'),('CH₄','outlet purity, dry','mol%')]
outs=''.join(f'<div style="display:flex;align-items:baseline;gap:2mm;padding:1.05mm 1.6mm;margin-bottom:1mm;border-radius:1.3mm;background:linear-gradient(180deg,#fbfefd,#eef7f3);border:.2mm solid #cfe6dc"><span style="font-weight:700;color:#1f7a63;min-width:10mm;font-size:8pt"><i>{a}</i></span><span>{b} <span class="small">({c})</span></span></div>' for a,b,c in OUT)
OBJ=[('O1','Qualitative behaviour','T-effect reversal, crossover loading L*, rankings'),('O2','Biomethane window','conditions with CH₄ ≥ 97.5 mol%'),('O3','Prediction accuracy','RMSE relative to replicate noise')]
objs=''.join(f'<div style="display:flex;gap:1.8mm;align-items:flex-start;margin-bottom:1.3mm"><div class="badge b-plum" style="width:5.6mm;height:5.6mm;font-size:6.2pt">{k}</div><div><div style="font-weight:600">{a}</div><div class="small">{b}</div></div></div>' for k,a,b in OBJ)
C=f'''<div style="width:50mm;display:flex;flex-direction:column;gap:2.6mm"><div class="panel p-teal"><div class="hd"><div class="badge b-teal">c</div><div><div class="ttl c-teal">Outputs</div><div class="sub">scored against the full factorial</div></div></div>{outs}</div>
<div class="panel p-plum" style="flex:1"><div class="hd"><div class="badge b-plum">d</div><div><div class="ttl c-plum">Engineering objectives</div></div></div>{objs}</div></div>'''
open('fig1.html','w').write(page(f'<div class="fig">{A}{ARW("#1d5fa8")}{B}{ARW("#c0621a")}{C}</div>',98))
# ================= Fig 2
X,Y,ym=L.solvent_arrays('MEA30','eta'); M=np.zeros((9,27))
for i,x in enumerate(X.astype(int)+1): M[x[0]*3+x[4], x[1]*9+x[2]*3+x[3]]=ym[i]
cmap=matplotlib.colormaps['viridis']; w,h=6.2,6.6
r=''.join(f'<rect x="{c*w+(c//9)*2.2:.1f}" y="{rr*h+(rr//3)*2.2:.1f}" width="{w-0.35}" height="{h-0.35}" fill="{matplotlib.colors.to_hex(cmap(M[rr,c]/100))}" rx=".5"/>' for rr in range(9) for c in range(27))
W=27*w+4.4; H=9*h+4.4
grad=''.join(f'<stop offset="{k/10}" stop-color="{matplotlib.colors.to_hex(cmap(k/10))}"/>' for k in range(11))
mos=f'''<svg width="100%" viewBox="-17 -12 {W+19} {H+30}"><defs><linearGradient id="vg">{grad}</linearGradient></defs>
<text x="{W/2}" y="-4" font-size="6.2" text-anchor="middle" fill="#5b6673">G = 15 &#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160; 25 &#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160; 35 m³ h⁻¹</text>{r}
<text x="-3" y="{h*1.5+2}" font-size="6" text-anchor="end" fill="#5b6673">L = 0</text><text x="-3" y="{h*4.5+4.2}" font-size="6" text-anchor="end" fill="#5b6673">0.2</text><text x="-3" y="{h*7.5+6.4}" font-size="6" text-anchor="end" fill="#5b6673">0.4</text>
<rect x="0" y="{H+5}" width="{W*0.55}" height="4" fill="url(#vg)" rx="1"/><text x="0" y="{H+16}" font-size="5.8" fill="#5b6673">0</text><text x="{W*0.55}" y="{H+16}" font-size="5.8" text-anchor="end" fill="#5b6673">100</text><text x="{W*0.55+4}" y="{H+9}" font-size="6" fill="#5b6673">measured η, % (MEA30)</text></svg>'''
facts=[('972 conditions × 2 replicates','1944 runs; 4 absorbents × 243 conditions'),('Single-run noise from paired replicates','σ<sub>e</sub> = 1.40 points for η; floor σ<sub>e</sub>/√2'),('Reference conclusions from all data','T-effect reversal, L*, rankings, CH₄ window')]
fl=''.join(f'<div style="display:flex;gap:1.6mm;margin-top:1.3mm"><div style="width:1.6mm;height:1.6mm;border-radius:50%;background:#1d5fa8;margin-top:1.1mm;flex:none"></div><div><div style="font-weight:600">{a}</div><div class="small">{b}</div></div></div>' for a,b in facts)
A2=f'''<div class="panel p-blue" style="width:66mm"><div class="hd"><div class="badge b-blue">a</div><div><div class="ttl c-blue">Experimental reference</div><div class="sub">replicated 3<sup>5</sup> full factorial; rows L × T, columns G × Q<sub>L</sub> × N</div></div></div>{mos}{fl}</div>'''
# cycle
cx,cy,R=88,74,40
def pt(a,r=R): t=np.deg2rad(a); return cx+r*np.cos(t), cy-r*np.sin(t)
arcs=''
for a0 in (90,0,-90,-180):
    a1=a0-90; xs=[pt(a)[0] for a in np.linspace(a0-17,a1+17,30)]; ys=[pt(a)[1] for a in np.linspace(a0-17,a1+17,30)]
    arcs+='<polyline points="'+' '.join(f'{x:.1f},{y:.1f}' for x,y in zip(xs,ys))+'" fill="none" stroke="#c0621a" stroke-width="1.8" marker-end="url(#ca)" opacity=".85"/>'
N=[(90,'1'),(0,'2'),(-90,'3'),(180,'4')]
nodes=''.join(f'<circle cx="{pt(a)[0]:.1f}" cy="{pt(a)[1]:.1f}" r="9" fill="#fff" stroke="#c0621a" stroke-width="1.8" filter="url(#ns)"/><text x="{pt(a)[0]:.1f}" y="{pt(a)[1]+3.3:.1f}" font-size="9.5" font-weight="700" text-anchor="middle" fill="#c0621a">{n}</text>' for a,n in N)
lab=f'''<text x="{cx}" y="{cy-R-21}" font-size="7.4" font-weight="600" text-anchor="middle" fill="#18212b">Select runs</text><text x="{cx}" y="{cy-R-13}" font-size="6.3" text-anchor="middle" fill="#5b6673">OFAT · FCCD · BBD · D-optimal · random · AL</text>
<text x="{cx+R+13}" y="{cy-2}" font-size="7.4" font-weight="600" fill="#18212b">Draw one</text><text x="{cx+R+13}" y="{cy+7}" font-size="7.4" font-weight="600" fill="#18212b">replicate</text>
<text x="{cx}" y="{cy+R+19}" font-size="7.4" font-weight="600" text-anchor="middle" fill="#18212b">Fit surrogate</text><text x="{cx}" y="{cy+R+27}" font-size="6.3" text-anchor="middle" fill="#5b6673">GPR · RSM · ANN · XGBoost · RF</text>
<text x="{cx-R-13}" y="{cy-2}" font-size="7.4" font-weight="600" text-anchor="end" fill="#18212b">Score vs</text><text x="{cx-R-13}" y="{cy+7}" font-size="7.4" font-weight="600" text-anchor="end" fill="#18212b">reference</text>
<text x="{cx}" y="{cy-1}" font-size="6.5" text-anchor="middle" fill="#c0621a" font-style="italic">active learning:</text><text x="{cx}" y="{cy+8}" font-size="6.5" text-anchor="middle" fill="#c0621a" font-style="italic">add one run</text>'''
cyc=f'<svg width="100%" viewBox="0 0 176 158"><defs><marker id="ca" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0 L6 3 L0 6 z" fill="#c0621a"/></marker><filter id="ns" x="-40%" y="-40%" width="180%" height="180%"><feDropShadow dx="0" dy="1" stdDeviation="1.2" flood-color="#5a2a08" flood-opacity=".18"/></filter></defs><circle cx="{cx}" cy="{cy}" r="{R-15}" fill="#fbf1e8"/>{arcs}{nodes}{lab}</svg>'
B2=f'''<div class="panel p-amber" style="width:56mm"><div class="hd"><div class="badge b-amber">b</div><div><div class="ttl c-amber">Replay loop</div><div class="sub">per absorbent × 100 seeds</div></div></div>{cyc}<div class="small" style="margin-top:1mm">Each seed fixes which replicate a selected condition returns and the random ordering of the candidate pool.</div></div>'''
C2=f'''<div style="width:50mm;display:flex;flex-direction:column;gap:2.6mm"><div class="panel p-teal"><div class="hd"><div class="badge b-teal">c</div><div><div class="ttl c-teal">Sufficiency</div></div></div>
<div>A criterion is met when <b>≥ 90% of seeds</b> satisfy it at a budget and at every larger budget.</div>
<div style="margin-top:1.6mm;display:flex;gap:1.6mm;flex-direction:column">{''.join(f'<div style="display:flex;gap:1.6mm;align-items:center"><div class="badge b-plum" style="width:5.2mm;height:5.2mm;font-size:6pt">{k}</div><span>{t}</span></div>' for k,t in [('O1','runs for qualitative behaviour'),('O2','runs for the biomethane window'),('O3','runs for noise-level accuracy')])}</div></div>
<div class="panel p-plum" style="flex:1"><div class="hd"><div class="badge b-plum">d</div><div><div class="ttl c-plum">Boundary of validity</div></div></div>
<div>One edge level of a variable (81 conditions) is withheld; models trained on the other 162 predict it.</div></div></div>'''
open('fig2.html','w').write(page(f'<div class="fig">{A2}{ARW("#1d5fa8")}{B2}{ARW("#c0621a")}{C2}</div>',100))
