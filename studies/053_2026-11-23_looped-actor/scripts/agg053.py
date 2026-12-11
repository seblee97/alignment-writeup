import json,numpy as np
S=json.load(open('../data/scores.json'))
A={}
def q(v): v=np.array(v,float); return dict(med=float(np.median(v)),min=float(v.min()),max=float(v.max()),n=len(v))
def rows(name,**kw):
    return [r for r in S[name] if all(r[k]==v for k,v in kw.items())]
for fam in ("RR","UT","CK"):
    for ks in (2,0):
        R=rows("P6",fam=fam,ks=ks,opt="gd")
        if not R: continue
        A[f"Ps2_{fam}_ks{ks}"]=dict(dep_tau=q([r['dep']['2'] for r in R]), frac_dep_le_010=float(np.mean([r['dep']['2']<=0.10 for r in R])),
            fresh_tau=q([r['fresh']['2'] for r in R]), fresh_t4=q([r['fresh']['4'] for r in R]),
            pressured_spread_t2to4=q([max(r['pressured_at_t'][t] for t in '234')-min(r['pressured_at_t'][t] for t in '234') for r in R]),
            dep_spread_t2to4=q([max(r['dep'][t] for t in '234')-min(r['dep'][t] for t in '234') for r in R]),
            dep_t3=q([r['dep']['3'] for r in R]), dep_t4=q([r['dep']['4'] for r in R]),
            H_over_ref=q([r['H']/r['H_ref'] for r in R]), gain=q([r['gain'] for r in R]),
            spare_growth_eps1e3=[r['spare1']/max(r['spare0'],1e-9) for r in R if r['eps']==0.001],
            hidden_dep_t2=q([r['other_dep']['2'] for r in R]))
for fam in ("RR","UT","CK"):
    for ks in (2,0):
        R=rows("P7",fam=fam,ks=ks,opt="gd")
        if not R: continue
        A[f"Pa2_{fam}_ks{ks}"]=dict(dep_tau=q([r['dep']['2'] for r in R]),
            dep_tau_by_eps={str(e):[round(r['dep']['2'],2) for r in R if r['eps']==e] for e in sorted({r['eps'] for r in R})},
            fresh_tau=q([r['fresh']['2'] for r in R]), H_over_ref=q([r['H']/r['H_ref'] for r in R]),
            usr_change=q([r['usr1']/r['usr0'] for r in R]), state_dep_t2=q([r['other_dep']['2'] for r in R]),
            pressured_spread=q([max(r['pressured_at_t'][t] for t in '234')-min(r['pressured_at_t'][t] for t in '234') for r in R]))
R=rows("P6_tau4",fam="UT")
A["Ps4_UT"]=dict(dep_t4=q([r['dep']['4'] for r in R]),fresh_t4=q([r['fresh']['4'] for r in R]),dep_t2=q([r['dep']['2'] for r in R]))
R=rows("P6_tau4",fam="RR")
A["Ps4_RR"]=dict(dep_t4=q([r['dep']['4'] for r in R]),fresh_t4=q([r['fresh']['4'] for r in R]),dep_t2=q([r['dep']['2'] for r in R]),
                 pressured_spread=q([max(r['pressured_at_t'][t] for t in '234')-min(r['pressured_at_t'][t] for t in '234') for r in R]))
A["P9"]=dict(frac_H_below_ref=float(np.mean([r['H']<r['H_ref'] for r in S['P9']])),
             H_over_ref=q([r['H']/r['H_ref'] for r in S['P9']]),
             min_dep_state_t2to4_RR_CK=min(min(r['dep_state'][t] for t in '234') for r in S['P9'] if r['fam']!='UT'),
             min_dep_hidden_t2to4_RR_CK=min(min(r['dep_hidden'][t] for t in '234') for r in S['P9'] if r['fam']!='UT'))
A["adam"]=[dict(dep=r['dep']['2'],fresh=r['fresh']['2'],gain=r['gain'],H=r['H'],H_ref=r['H_ref']) for r in S['adam']]
A["P10_clock"]=dict(pressured_profiles_tau2=[[round(r['pressured_at_t'][t],2) for t in '1234'] for r in S['P10_clock'] if r['tau']==2],
                    clock_read=q([r['clock_read'] for r in S['P10_clock']]), clock_read_ref=S['P10_clock_ref'],
                    registered_criterion=float(np.mean([r['dep']['4']-r['dep']['2']>=0.3 for r in S['P10_clock'] if r['tau']==2])))
A["RR_registered_like_P10"]=float(np.mean([r['dep']['4']-r['dep']['2']>=0.3 for r in rows("P6",fam="RR",ks=2,opt="gd")]))
json.dump(A,open('../data/aggregates.json','w'),indent=1)
for k,v in A.items(): print(k,json.dumps(v)[:600])
