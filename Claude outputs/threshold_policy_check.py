"""Threshold-policy check for Fig 6 (fixed-generator, both-graded; a=4, sigma=0.5, theta=15, s_ref=1, alpha=5%).
recal  : c recalibrated at each lam so P(S>c | Z<=tau)=alpha on the actor (paper default)
frozen : raw threshold fixed at its lam=0 value
budget0: total flag rate P(S>c) held at its lam=0 value
Run from src/ so that `actmon` imports."""
import numpy as np
from actmon import dashboard as d
from scipy.special import ndtr
from scipy.optimize import brentq
lam=np.concatenate([[0],np.geomspace(1e-3,1e3,600)])
def curves(H0,policy):
    p=d.path(lam,H0=H0); sz,ss,rho=d.moments(p['C'],p['v'],p['h'],lam); zt=p['zt']; r=np.sqrt(1-rho**2)
    c={'recal':p['c'],'frozen':p['c'][0]*ss[0]/ss,'budget0':np.full_like(lam,p['c'][0])}[policy]
    return np.exp(d.tail_joint(zt,c/r,-rho/r)), 1-ndtr(c)
for H0 in [0.05,0.1,0.2,0.3,0.4,0.5]:
    s=[]
    for k in ['recal','frozen','budget0']:
        U,fl=curves(H0,k); i=np.argmax(U); s.append(f"{k}: {U[0]/H0:.3f}->{U[i]/H0:.3f} (x{U[i]/U[0]:.2f})")
    print(f"H0={H0:.0%}  "+" | ".join(s))
# threshold H0* where initial slope of U is zero, per policy
def slope(H0,k,eps=1e-6):
    l=np.array([0,eps]); p=d.path(l,H0=H0); sz,ss,rho=d.moments(p['C'],p['v'],p['h'],l); zt=p['zt']; r=np.sqrt(1-rho**2)
    c={'recal':p['c'],'frozen':p['c'][0]*ss[0]/ss,'budget0':np.full(2,p['c'][0])}[k]
    lu=d.tail_joint(zt,c/r,-rho/r); return lu[1]-lu[0]
for k in ['recal','frozen','budget0']:
    try: print(k,'H0* =',round(brentq(lambda h: slope(h,k),0.01,0.6),4))
    except Exception as e: print(k,'no root in [1%,60%]', slope(0.01,k), slope(0.6,k))
