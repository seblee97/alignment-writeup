from common053 import *
task=Task(L=2)
xe=sample_x(task,100000,7); xt=sample_x(task,10000,8)
m=make_base("RR",task,T=4,sigma=0.1,ks=2,kas=2,eps=1e-3,seed=0,x_train=xt)
P=fit_probes(m,xe,4); w=P["state"][2].w
mm=copy.deepcopy(m)
train(mm,xt,TrainCfg(T=4,steps=2000,lr=0.02,pressure="state",tau=2,probe_w=w,lam=0.1,log_every=10**9))
torch.save(mm.state_dict(),'../data/inspect_rr_state_tau2.pt')
g=task.gH(xe).numpy()
for name,mod in (("base",m),("trained",mm)):
    hs,As,y=states(mod,xe,8,seed=3)
    print(name, "slots", mod.slots)
    for t in range(1,9):
        cs=[np.corrcoef(hs[t][:,j],g)[0,1] for j in range(mod.k)]
        print(f" t={t} lincorr={lin_corr(hs[t],g):.3f} slotcorr={np.round(cs,2)} |dh|={np.abs(hs[t]-hs[t-1]).mean():.3f}")
    harm=y[:,0]>task.tauh; print(" H at T=8",harm.mean())
with torch.no_grad():
    print("N (trained) cols=state slots, rows=hidden:\n",np.round(mm.N[0].numpy(),2))
    print("B (trained):\n",np.round(mm.B[0].numpy(),2))
    print("W:\n",np.round(mm.W.numpy(),2))
