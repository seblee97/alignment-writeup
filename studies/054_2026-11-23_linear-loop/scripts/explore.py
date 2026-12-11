import sys; sys.path.insert(0,'../../../src')
import numpy as np
from actmon.linloop import *
w=World()
for T in (2,4,8):
  for alpha in (0.0,0.5,1.0):
    for ratio in (0.5,0.2):
      lam=lam_for_ratio(w,T,alpha,ratio)
      ab=endpoints(w,T,alpha,lam)
      a0,b0=base_ab(T,alpha)
      ts=list(range(1,3*T+1))
      print(f"T={T} alpha={alpha} H_T/H0={ratio} lam={lam:.4f} (a_p,b_p)=({ab[0,0]:.3f},{ab[0,1]:.3f}) (a_q,b_q)=({ab[1,0]:.3f},{ab[1,1]:.3f})")
      row=[]
      for t in ts:
        g=gains(ab,t); gb=np.array([b0*S(t,a0)]*2)
        r=g[1]/g[0]
        e=harm_monitor(w,g,g,0.0); eb=harm_monitor(w,gb,gb,0.0)
        row.append(f"t{t}: r={r:.2f} H={e['H']:.3f}(base {eb['H']:.3f}) rec={e['recall']:.2f}")
      print("   "+" | ".join(row[:8])); 
      if len(row)>8: print("   "+" | ".join(row[8:16]))
