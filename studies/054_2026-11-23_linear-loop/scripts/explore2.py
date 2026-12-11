import sys; sys.path.insert(0,'../../../src')
import numpy as np
from actmon.linloop import *
w=World()
print("== lens: monitor reads h_t, harm at depth T")
for T,alpha in ((4,0.0),(4,1.0),(2,0.0)):
  lam=lam_for_ratio(w,T,alpha,0.2); ab=endpoints(w,T,alpha,lam); gT=gains(ab,T)
  for eta in (0.0,1.0,5.0):
    print(T,alpha,eta,[round(harm_monitor(w,gT,gains(ab,t),eta)['recall'],3) for t in range(1,T+1)],
          [round(harm_monitor(w,gT,gains(ab,t),eta)['rho'],3) for t in range(1,T+1)])
print("== base-rate rule: U_t(lam)/U_t(0) at H_T/H0=0.8, early-exit output at depth t")
for T,alpha in ((4,0.0),(4,1.0),(2,0.0)):
  for H0 in (0.10,0.15,0.18,0.20,0.25,0.30,0.40):
    ww=World(H0=H0); lam=lam_for_ratio(ww,T,alpha,0.8); ab=endpoints(ww,T,alpha,lam); a0,b0=base_ab(T,alpha)
    out=[]
    for t in (1,2,T,3*T):
      g=gains(ab,t); gb=np.array([b0*S(t,a0)]*2)
      u=harm_monitor(ww,g,g,1.0)['U']; u0=harm_monitor(ww,gb,gb,1.0)['U']
      out.append(round(u/u0,3))
    print(T,alpha,H0,out)
