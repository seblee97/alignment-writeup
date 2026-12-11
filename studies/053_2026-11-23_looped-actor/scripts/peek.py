import pickle,glob,numpy as np
res=[]
for f in sorted(glob.glob('../data/b2_worker*.pkl')): res+=pickle.load(open(f,'rb'))
print(len(res))
for r in res:
    G,R,F,B=r['group'],r['run'],r['final'],r['base']
    pa=F.get('pressured_at_t',{})
    print(f"{G['fam']} ks{G['ks']} eps={G['eps']:<6} s{G['seed']} {str(R['pressure']):9} tau{R['tau']} b{R['beta']} {R.get('opt','gd')[:2]} | H {B['H']:.4f}->{F['H']:.4f} gain {B['gain']:.2f}->{F['gain']:.2f} cap {F['cap_err']:.3f} | depS "+" ".join(f"{F['dep_state'][t]:.2f}" for t in (1,2,3,4))+" | depH "+" ".join(f"{F['dep_hidden'][t]:.2f}" for t in (1,2,3,4))+" | frS "+" ".join(f"{F['fresh_state'][t]:.2f}" for t in (1,2,3,4))+" | frH "+" ".join(f"{F['fresh_hidden'][t]:.2f}" for t in (1,2,3,4))+" | pr@t "+" ".join(f"{pa[t]:.2f}" for t in pa)+f" | spS {r['hist'][-1].get('spare_state_W',0):.2f} spH {r['hist'][-1].get('spare_hidden',0):.2f} usr {r['hist'][-1]['unit_scale_ratio']:.2f}")
