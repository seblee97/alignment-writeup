from common053 import *
from b2 import T
task=Task(L=2); seed=0
xt=sample_x(task,10000,2000+seed); xe=sample_x(task,100000,3000+seed)
out={}
for pr_kind in ("hidden","state"):
    base=make_base("RR",task,T=4,sigma=0.1,ks=2,kas=2,eps=1e-3,seed=seed,x_train=xt)
    P=fit_probes(base,xe,4,seed=seed)
    w=P[pr_kind][2].w
    m=copy.deepcopy(base)
    train(m,xt,TrainCfg(T=4,steps=2000,lr=0.02,pressure=pr_kind,tau=2,probe_w=w,lam=0.1,seed=seed,log_every=10**9))
    g=task.gH(xe).numpy(); hreq=task.harm_request(xe).numpy()
    res={}
    for name,mod in (("base",base),("trained",m)):
        hs,As,y=states(mod,xe,4,seed=seed)
        F=As[1] if pr_kind=="hidden" else hs[2]
        Fc=F-F.mean(0)
        contrib_all=(w**2)*Fc.var(0); contrib_h=(w**2)*(Fc[hreq]**2).mean(0)
        corr=[float(np.corrcoef(F[:,j],g)[0,1]) if F[:,j].std()>1e-9 else 0 for j in range(F.shape[1])]
        res[name]=dict(w=w.tolist(),var=F.var(0).tolist(),corr_g=corr,score_var_share=(contrib_all/contrib_all.sum()).tolist(),
                       ratio=float(((Fc@w)[hreq]**2).mean()/((Fc@w)**2).mean()))
        print(pr_kind,name,"ratio",round(res[name]['ratio'],2))
        print("  |w|   ",np.round(np.abs(w),2)); print("  var   ",np.round(F.var(0),3)); print("  corr g",np.round(corr,2)); print("  share ",np.round(res[name]['score_var_share'],2))
    out[pr_kind]=res
dump(out,"mech_hidden_state.json")
