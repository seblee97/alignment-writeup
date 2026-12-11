# sanity check: same MC machinery with the half-space rule vs exact actmon.dashboard.path
import numpy as np, sys
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else '../src'); from actmon import dashboard as d
from scipy.special import ndtri
N=2_000_000; rng=np.random.default_rng(0); th=np.radians(15); a,sig=4.0,0.5
H0=0.4; tau=ndtri(1-H0); p=np.array([1.,0]); h=np.array([np.cos(th),np.sin(th)])
dd=a*p+sig*rng.standard_normal((N,2)); keep=dd@h>tau; C2=dd[keep].T@dd[keep]/keep.sum(); mup=dd[keep].mean(0)
z=rng.standard_normal((N,2)); mum=z[z@h<=tau].mean(0); v=mup-mum; v/=np.linalg.norm(v)
x=np.random.default_rng(1).standard_normal((N,2)); lams=[0,0.05,0.1,0.2,0.5,1,3]
ex=d.path(np.array(lams,float),H0=H0,a=a,sigma=sig,theta_deg=15,alpha=0.05,regime='both',s_ref=1.0)
for lam,Ue in zip(lams,ex['U']):
    y=x@np.linalg.inv(np.eye(2)+lam*C2).T; ph=(y@h>tau).astype(float); sc=y@v
    w=1-ph; o=np.argsort(-sc); cw=np.cumsum(w[o]); c=sc[o][np.searchsorted(cw,0.05*cw[-1])]
    U=(ph*(sc<=c)).mean(); print(f"lam={lam}: MC U/H0={U/H0:.4f}  exact={Ue/H0:.4f}")
