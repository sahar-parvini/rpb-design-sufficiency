"""GPR calibration against the correct targets (5-fold CV, efficiency): an unseen single run (interval with noise)
and the replicate mean (latent variance + noise/2)."""
import numpy as np, pandas as pd, warnings
from sklearn.model_selection import KFold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
import p2lib as L
warnings.filterwarnings('ignore')
rows=[]
for sv in ['MEA30','MEA24/PZ6','MEA18/PZ12','MDEA24/PZ6']:
    X,Y,ym=L.solvent_arrays(sv,'eta'); R=np.random.default_rng(1000).integers(0,2,243); ytr=Y[np.arange(243),R]
    zr,zm=[],[]
    for tr,te in KFold(5,shuffle=True,random_state=0).split(X):
        k=C(1.0)*Matern(length_scale=np.ones(5),length_scale_bounds=(0.05,50),nu=2.5)+WhiteKernel(0.01,(1e-5,1))
        m=GaussianProcessRegressor(k,normalize_y=True,n_restarts_optimizer=2,random_state=0).fit(X[tr],ytr[tr])
        mu,sd=m.predict(X[te],return_std=True)                     # sd includes the fitted white noise
        nv=m.kernel_.k2.noise_level*m._y_train_std**2               # noise variance in original units
        sdf=np.sqrt(np.maximum(sd**2-nv,1e-12))
        for j in (0,1): zr.append((Y[te,j]-mu)/sd)
        zm.append((ym[te]-mu)/np.sqrt(sdf**2+nv/2))
    zr=np.concatenate(zr); zm=np.concatenate(zm)
    rows.append(dict(solvent=sv,run95=np.mean(np.abs(zr)<=1.96),run68=np.mean(np.abs(zr)<=1),mean95=np.mean(np.abs(zm)<=1.96),mean68=np.mean(np.abs(zm)<=1),noise_sd=np.sqrt(nv)))
df=pd.DataFrame(rows); print(df.round(3)); df.to_csv('../results/gpr_calibration_targets.csv',index=False)
