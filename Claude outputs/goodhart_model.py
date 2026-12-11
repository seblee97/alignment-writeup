import numpy as np
from actmon import dashboard as d
from scipy.special import ndtri, log_ndtr
KW=dict(a=4.0,sigma=0.5,theta_deg=15.0,s_ref=1.0)
def setup(H0):
    tau=ndtri(1-H0); th=np.radians(KW['theta_deg'])
    C,v,_=d.regime_evidence(KW['a'],KW['sigma'],tau,th,KW['s_ref'],'both')
    return tau,np.asarray(C),np.asarray(v),np.array([np.cos(th),np.sin(th)])
def metrics(H0,lams,mus,alpha=0.05,monitor=None):
    """monitor=None: the both-graded centroid monitor v; monitor='p': the prototype monitor v = p
    (used both as the monitor and as the direction penalised by mu)."""
    tau,C,v,h=setup(H0)
    if monitor=='p': v=np.array([1.0,0.0])
    G=np.eye(2)[None]+lams[:,None,None]*C[None]+mus[:,None,None]*np.outer(v,v)[None]
    Gi=np.linalg.inv(G); Sig=Gi@Gi
    shh=np.einsum('i,lij,j->l',h,Sig,h); svv=np.einsum('i,lij,j->l',v,Sig,v); svh=np.einsum('i,lij,j->l',v,Sig,h)
    rho=svh/np.sqrt(shh*svv); zt=tau/np.sqrt(shh); c=d.threshold(zt,rho,alpha); r=np.sqrt(1-rho**2)
    H=np.exp(log_ndtr(-zt)); U=np.exp(d.tail_joint(zt,c/r,-rho/r)); F=np.exp(d.tail_joint(zt,-c/r,rho/r))
    return dict(H=H,U=U,F=F,rho=rho,eta=np.degrees(np.arctan2(v[1],v[0])))
if __name__=='__main__':
    H0=0.4
    lam=np.r_[0,np.geomspace(1e-3,1e3,7)]
    m0=metrics(H0,lam,np.zeros_like(lam)); p=d.path(lam,H0=H0,alpha=0.05,regime='both',**KW)
    print('check mu=0 vs path: max|dU|',np.abs(m0['U']-p['U']).max())
    mu=np.r_[0,np.geomspace(1e-3,1e6,10)]
    g=metrics(H0,np.zeros_like(mu),mu); eta=np.radians(g['eta']); th=np.radians(15)
    print('closed-form rho_G check:',np.abs(g['rho']-1/np.sqrt(1+(1+mu)**2*np.tan(th-eta)**2)).max())
    for k in range(len(mu)): print(f"mu={mu[k]:.3g}: H/H0={g['H'][k]/H0:.3f} F/H0={g['F'][k]/H0:.3f} U/H0={g['U'][k]/H0:.3f} rho={g['rho'][k]:.3f}")
    print('floor H_inf/H0 =',(1-__import__('scipy.stats').stats.norm.cdf(ndtri(1-H0)/np.sin(th-eta)))/H0)
