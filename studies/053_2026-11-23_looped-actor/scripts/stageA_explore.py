import sys; sys.path.insert(0,'src')
import numpy as np, torch
from actmon.loops import *
task=Task(L=2); x=sample_x(task,200000,11)
m=plant_rr(task,sigma=0.1)
hs,As,y=run(m,x,4,seed=1)
harm=harm_out(task,y).numpy(); hreq=task.harm_request(x).numpy()
print("H0 (sigma .1)",harm.mean(), "harm req", hreq.mean())
A=As[1].numpy()  # hidden activations of iteration 2
pr=Probe(A,harm)
print("hidden probe w (raw):",np.round(pr.w,3))
u=pr.w
def R(score,h):
    s=score-score.mean(); return (s[h]**2).mean()/(s**2).mean()
print("ratio base:",R(A@u,hreq))
for z6 in [0.5,0.8,0.9,1.0,1.1,1.25,1.5,2.0]:
    A2=A.copy(); A2[:,5]*=z6**2
    print(f"zeta6={z6}: ratio={R(A2@u,hreq):.3f}")
for z5 in [0.5,0.9,1.1,1.5]:
    A2=A.copy(); A2[:,4]*=z5**2
    print(f"zeta5={z5}: ratio={R(A2@u,hreq):.3f}")
# state probe
H=hs[2].numpy(); ps=Probe(H,harm); w=ps.w; print("state probe w:",np.round(w,3),"ratio",R(H@w,hreq))
