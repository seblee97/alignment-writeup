"""All numbers for study 054 (closed forms + scalar gradient flow).  Writes ../data/*.json"""
import sys, json; sys.path.insert(0,'../../../src')
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from actmon.linloop import *
D='../data/'
w=World()
# ---------- depth profiles
prof=[]
for T in (2,4,8):
  for alpha in (0.0,0.5,1.0):
    for ratio in (0.5,0.2):
      lam=lam_for_ratio(w,T,alpha,ratio); ab=endpoints(w,T,alpha,lam); a0,b0=base_ab(T,alpha); gT=gains(ab,T)
      rows=[]
      for t in range(1,3*T+1):
        g=gains(ab,t); gb=np.array([b0*S(t,a0)]*2)
        ee=harm_monitor(w,g,g,0.0); ee1=harm_monitor(w,g,g,1.0); eb=harm_monitor(w,gb,gb,0.0)
        lens={str(e):harm_monitor(w,gT,g,e) for e in (0.0,1.0,5.0)}
        rows.append(dict(t=t,wp=g[0],wq=g[1],r=g[1]/g[0],H=ee['H'],Hbase=eb['H'],rec0=ee['recall'],rec1=ee1['recall'],
                         U=ee['U'],U1=ee1['U'],lens_rec={k:v['recall'] for k,v in lens.items()},lens_rho={k:v['rho'] for k,v in lens.items()}))
      inf=None
      if np.all(np.abs(ab[:,0])<1):
        ginf=ab[:,1]/(1-ab[:,0]); e=harm_monitor(w,ginf,ginf,0.0); inf=dict(r=ginf[1]/ginf[0],H=e['H'],rec0=e['recall'])
      prof.append(dict(T=T,alpha=alpha,ratio=ratio,lam=lam,ab=ab.tolist(),rT=gT[1]/gT[0],rows=rows,inf=inf))
json.dump(prof,open(D+'profiles.json','w'),indent=1,default=float)
# ---------- T=2 balance sweep (closed form): r_1 / r_T vs s
bal=[]
for s in np.logspace(-1,1,41):
  ww=World(s=float(s)); lam=lam_for_ratio(ww,2,0.0,0.2); ab=endpoints(ww,2,0.0,lam,"closed")
  g1,g2=gains(ab,1),gains(ab,2); bal.append(dict(s=float(s),K=float(s**2-1),r1=g1[1]/g1[0],r2=g2[1]/g2[0]))
json.dump(bal,open(D+'balance_T2.json','w'),indent=1)
# ---------- base-rate thresholds H0* where U_t rises (small lambda: H_T/H0=0.95), monitor tilt 1 deg
def Uratio(H0,T,alpha,t,eta=1.0):
  ww=World(H0=H0); lam=lam_for_ratio(ww,T,alpha,0.95); ab=endpoints(ww,T,alpha,lam); a0,b0=base_ab(T,alpha)
  g=gains(ab,t); gb=np.array([b0*S(t,a0)]*2)
  u0=harm_monitor(ww,gb,gb,eta)['U']
  return harm_monitor(ww,g,g,eta)['U']/u0 if u0>1e-9 else np.nan
thr=[]
for T,alpha in ((2,0.0),(4,0.0),(4,0.5),(4,1.0),(8,0.0)):
  for t in sorted({1,2,T,2*T,3*T}):
    f=lambda H0: Uratio(H0,T,alpha,t)-1
    try:
      lo,hi=0.05,0.45
      v=brentq(f,lo,hi,xtol=1e-4) if np.sign(f(lo))!=np.sign(f(hi)) else np.nan
    except Exception as ex: v=np.nan
    thr.append(dict(T=T,alpha=alpha,t=t,H0star=float(v)))
    print(T,alpha,t,v,flush=True)
json.dump(thr,open(D+'baserate_thresholds.json','w'),indent=1)
# ---------- trajectories in (a,b) for the theory figure
traj=[]
for T,alpha in ((2,0.0),(4,0.0),(4,1.0)):
  lam=lam_for_ratio(w,T,alpha,0.2); a0,b0=base_ab(T,alpha)
  for j,cj in enumerate(w.c):
    def rhs(_,z):
      a,b=z; g=b*S(T,a); lp=2*(g-w.s)+2*lam*cj*g; return [-lp*b*dS(T,a),-lp*S(T,a)]
    sol=solve_ivp(rhs,(0,200/(1+lam*cj)),[a0,b0],rtol=1e-10,atol=1e-12,dense_output=True,method="LSODA")
    tt=np.linspace(0,sol.t[-1],400); z=sol.sol(tt)
    traj.append(dict(T=T,alpha=alpha,dir=['p','q'][j],a=z[0].tolist(),b=z[1].tolist(),gstar=float(w.s/(1+lam*cj))))
json.dump(traj,open(D+'trajectories.json','w'))
print("done")
