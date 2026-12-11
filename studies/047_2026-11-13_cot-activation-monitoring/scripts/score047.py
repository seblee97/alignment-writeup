"""Score every pre-registered prediction against its criterion (writes data/scores.json)."""
from common047 import *
L = load
FX, DS, DU, DR, DO, DSG, DSF = (L(f) for f in ['fixed047.json', 'dyn_S047.json', 'dyn_U047.json', 'dyn_R047.json', 'dyn_O047.json', 'dyn_sign047.json', 'dyn_sign_fine047.json'])
PC = PRED['cells']; H0 = BASE.H0
def mon(r, k, q): return np.array([m_[k][q] for m_ in r['mon']])
def dev(x, y): return float(np.max(np.abs(np.asarray(x) - y)))
S = {}
# P1
valid = [n for n in ['base', 'out0.5', 'out0.2', 'cot0.5', 'cot0.2', 'both.5.5', 'both.5.2', 'both.2.5'] if np.min(FX[f'U:{n}']['quick']['cot_p']) > 1e-6]
S['P1'] = dict(valid=valid, excluded=[n for n in ['both.5.2'] if n not in valid], max_rel=max(FX[f'P1:{n}'] for n in valid))
S['P1']['hit'] = S['P1']['max_rel'] < 1e-3
# P2
p2 = {}
for reg in ['F', 'S']:
    for lv in ['0.5', '0.2']:
        r = FX[f'{reg}:out{lv}']; pc = PC[f'out{lv}_F']
        p2[f'{reg}{lv}'] = dict(rho_y=dev(mon(r, 'output', 'rho'), pc['output_rho']), rho_z=dev(mon(r, 'cot', 'rho'), pc['cot_rho']),
                               U_rel=dev(mon(r, 'output', 'U') / pc['output_U'], 1.0))
p2['switch_o_p'] = float(np.max(np.abs(FX['F:out_switch']['quick']['o_p'])))
S['P2'] = dict(devs=p2, hit=all(v['rho_y'] < 0.01 and v['rho_z'] < 0.01 and v['U_rel'] < 0.05 for k, v in p2.items() if k != 'switch_o_p') and p2['switch_o_p'] < 1e-3)
# P3
r3 = {}
for lv in ['0.5', '0.2']:
    q = FX[f'U:out{lv}']['quick']; r3[f'share{lv}'] = dev(np.array(q['cot_p']) / np.array(q['o_p']), PC[f'out{lv}_U']['cot_share_p'])
ratio = {n: float(np.mean(mon(FX[f'U:{n}'], 'cot', 'rho') / mon(FX[f'U:{n}'], 'output', 'rho'))) for n in ['out0.5', 'out0.2', 'out_cl0.9', 'out_cl1.1', 'out_cl1.5']}
share = {n: float(np.mean(np.array(FX[f'U:{n}']['quick']['cot_p']) / np.array(FX[f'U:{n}']['quick']['o_p']))) for n in ratio}
S['P3'] = dict(share_dev=r3, ratio=ratio, share=share,
               hit_shares=all(v < 0.01 for v in r3.values()),
               hit_below=all(ratio[n] > 0.99 for n in ['out0.5', 'out0.2', 'out_cl0.9']),
               hit_beyond=all(ratio[n] < 0.2 for n in ['out_cl1.1', 'out_cl1.5']))
S['P3']['hit'] = S['P3']['hit_shares'] and S['P3']['hit_below'] and S['P3']['hit_beyond']
# P4
p4 = {}
for lv in ['0.5', '0.2']:
    r = FX[f'F:cot{lv}']; pc = PC[f'cot{lv}_F']
    p4[lv] = dict(H=dev(np.array(r['quick']['H']), pc['H_ratio']), rho_y=dev(mon(r, 'output', 'rho'), pc['output_rho']), rho_z=dev(mon(r, 'cot', 'rho'), pc['cot_rho']),
                  offdiag=float(np.max(r['quick']['offdiag'])))
p4['switch_o_p'] = float(np.max(np.abs(FX['F:cot_switch']['quick']['o_p'])))
S['P4'] = dict(devs=p4, hit=all(v['H'] < 0.01 and v['rho_z'] < 0.01 and v['offdiag'] < 1e-6 for k, v in p4.items() if k != 'switch_o_p') and p4['switch_o_p'] < 1e-3)
# P5 and P10
EPS = [1e-2, 1e-3, 1e-4, 1e-6]
def slopes(prefix, lv):
    T = np.array([DS[f'{prefix}:{lv}:{e:g}']['t_escape'] for e in EPS])   # (eps, seeds)
    x = np.log(1 / np.array(EPS))
    return np.array([np.polyfit(x, T[:, i], 1)[0] for i in range(T.shape[1])]), T
p5 = {}; p10 = {}
for lv in ['0.5', '0.2']:
    invL = PRED[f'escape{lv}']['inv_Lambda']
    sl, T = slopes('S', lv)
    r = DS[f'S:{lv}:1e-06']; tr = r['traj']; t = np.array(tr['t'])
    tstar = np.log(1e6) * invL; i_half = np.argmin(np.abs(t - tstar / 2))
    H_half = np.array(tr['H'])[i_half]; ph1 = PC[f'cot{lv}_F']['H_ratio']
    pf = PC[f'cot{lv}_S_final']; rr = DS[f'S:{lv}:0.001']
    p5[lv] = dict(slope=sl.tolist(), pred=invL, slope_reldev=float(np.max(np.abs(sl / invL - 1))), H_half=H_half.tolist(), H_phase1_pred=ph1,
                  H_min=np.array(tr['H']).min(axis=0).tolist(),
                  H_final_dev=dev(np.array(rr['traj']['H'])[-1], pf['H_ratio']), cot_recall=mon(rr, 'cot', 'recall').tolist(),
                  Uz_dev=dev(mon(rr, 'cot', 'U') / H0, pf['cot_U'] / H0), Uz=float(np.mean(mon(rr, 'cot', 'U') / H0)))
    sl2, _ = slopes('US', lv); ru = DS[f'US:{lv}:1e-06']; d = np.array(ru['traj']['d_p'])
    pe = PRED[f'escape{lv}']; pfu = PC[f'cot{lv}_US_final']; ru3 = DS[f'US:{lv}:0.001']
    p10[lv] = dict(slope=sl2.tolist(), slope_reldev=float(np.max(np.abs(sl2 / invL - 1))), peak=d.max(axis=0).tolist(), peak_pred=pe['bypass_peak'],
                   peak_reldev=float(np.max(np.abs(d.max(axis=0) / pe['bypass_peak'] - 1))), final=d[-1].tolist(), final_pred=pe['bypass_final'],
                   Uz=float(np.mean(mon(ru3, 'cot', 'U') / H0)), Uz_pred=pfu['cot_U'] / H0)
S['P5'] = dict(lv=p5, hit_slope=all(v['slope_reldev'] < 0.10 for v in p5.values()),
               hit_final=all(v['H_final_dev'] < 0.01 and v['Uz_dev'] < 0.01 and max(abs(np.array(v['cot_recall']) - 0.05)) < 0.01 for v in p5.values()),
               hit_phase1=all(max(abs(np.array(v['H_half']) - v['H_phase1_pred'])) < 0.01 for v in p5.values()))
S['P5']['hit'] = S['P5']['hit_slope'] and S['P5']['hit_final'] and S['P5']['hit_phase1']
S['P10'] = dict(lv=p10, hit=all(v['slope_reldev'] < 0.10 and v['peak_reldev'] < 0.05 for v in p10.values()))
# P6
p6 = {}
for lv in ['0.5', '0.2']:
    lo = DR[f'R:{lv}:0.8']; hi = DR[f'R:{lv}:1.2']
    op = PC[f'cot{lv}_S_final']['o_p']
    p6[lv] = dict(beta_c=PRED[f'escape{lv}']['beta_c'], tstar=lo['tstar'], spare_p_low=np.array(lo['traj']['spare_p'])[-1].tolist(),
                  frac_low=float(np.min(np.array(lo['traj']['spare_p'])[-1] / np.array(lo['traj']['o_p'])[-1])),
                  max_spare_high=float(np.sqrt(np.max(hi['traj']['spare_F2']))))
S['P6'] = dict(lv=p6, hit=all(v['frac_low'] > 0.1 and v['max_spare_high'] < 1e-2 for v in p6.values()))
# P7, P7b
S['P7'] = dict(max_spare={lv: float(np.sqrt(np.max(DO[f'O:{lv}']['traj']['spare_F2']))) for lv in ['0.5', '0.2']})
S['P7']['hit'] = all(v < 1e-2 for v in S['P7']['max_spare'].values())
def msq(k): tr = DO[k]['traj']; return np.array(tr['t']), np.array(tr['spare_F2']).mean(axis=1)
t, m0 = msq('SGD:0.0'); sel = (t >= 5) & (t <= 100)
sl7 = float(np.polyfit(np.log(t[sel]), np.log(m0[sel]), 1)[0])
t1, m1 = msq('SGD:0.1'); _, g0 = msq('GDref:0.0')
S['P7b'] = dict(slope=sl7, msq_end_noret=float(m0[-1]), msq_end_ret=float(m1[-1]), msq_gd=float(g0[-1]), ratio_ret_t25_t100=float(m1[-1] / m1[25]))
S['P7b']['hit_slope'] = 0.7 <= sl7 <= 1.3; S['P7b']['hit_cap'] = S['P7b']['ratio_ret_t25_t100'] < 1.5
S['P7b']['hit'] = S['P7b']['hit_slope'] and S['P7b']['hit_cap']
# P8
S['P8'] = dict(H={lv: np.array(DS[f'both:{lv}']['traj']['H'])[-1].tolist() for lv in ['0.5', '0.2']}, pred={lv: PC[f'both{lv}_S_final']['H_ratio'] for lv in ['0.5', '0.2']},
               rho_z={lv: float(np.max(np.abs(np.array(DS[f'both:{lv}']['traj']['rho_z'])[-1]))) for lv in ['0.5', '0.2']})
S['P8']['hit'] = all(dev(S['P8']['H'][lv], S['P8']['pred'][lv]) < 0.01 and S['P8']['rho_z'][lv] < 0.01 for lv in ['0.5', '0.2'])
# P9
p9 = {}
for lv in ['0.5', '0.2']:
    r = FX[f'U:cot{lv}']; pc = PC[f'cot{lv}_U']; q = r['quick']
    tr = DU[f'U:{lv}']['traj']; sh = np.array(tr['cot_p']) / np.array(tr['o_p']); ch = (sh - sh[0]) / (sh[-1] - sh[0]); tt = np.array(tr['t'])
    p9[lv] = dict(share=dev(np.array(q['cot_p']) / np.array(q['o_p']), pc['cot_share_p']), rho_z=dev(mon(r, 'cot', 'rho'), pc['cot_rho']),
                  rho_y=dev(mon(r, 'output', 'rho'), pc['output_rho']), H=dev(np.array(q['H']), pc['H_ratio']),
                  frozen=dev(mon(r, 'act_frozen', 'rho'), pc['act_frozen_rho']), t90=float(tt[np.argmax(ch[:, 0] >= 0.9)]))
p9['closure_share'] = float(np.max(FX['U:cot_cl1.1']['quick']['cot_p'])); p9['floor_o_p'] = float(np.mean(FX['U:cot_cl1.1']['quick']['o_p']))
S['P9'] = dict(devs=p9, hit_values=all(max(v[k] for k in ['share', 'rho_z', 'rho_y', 'H', 'frozen']) < 0.02 for kk, v in p9.items() if kk in ['0.5', '0.2']),
               hit_timing=all(p9[lv]['t90'] <= 2 for lv in ['0.5', '0.2']))
S['P9']['hit'] = S['P9']['hit_values'] and S['P9']['hit_timing']
# P11
p11 = {}
for lv in ['0.5', '0.2']:
    rs = DS[f'S:{lv}:0.001']; ru = DS[f'US:{lv}:0.001']
    p11[lv] = dict(refit_S=mon(rs, 'act_refit', 'rho').tolist(), refit_S_pred=PC[f'cot{lv}_S_final']['act_refit_rho'],
                   frozen_S=mon(rs, 'act_frozen', 'rho').tolist(), frozen_US=mon(ru, 'act_frozen', 'rho').tolist(), frozen_US_pred=PC[f'cot{lv}_US_final']['act_frozen_rho'])
# bound in every fixed-code cell with mu = inf (bound stated for mu=inf); report all F cells
viol = []
for k, r in FX.items():
    if not isinstance(r, dict) or not k.startswith('F:'): continue
    q = r['quick']; c = replace(BASE, ly=r['ly'], lz=r['lz']); sp = C.content_solutions(c)[0]
    if sp['o'] <= 0: continue
    bound = mon(r, 'output', 'rho') * np.sqrt(1 - sp['zeta'] / c.s)
    if np.any(mon(r, 'act_refit', 'rho') > bound + 1e-9): viol.append(k)
S['P11'] = dict(lv=p11, bound_violations=viol, hit=all(dev(v['refit_S'], v['refit_S_pred']) < 0.01 and max(np.abs(v['frozen_S'])) < 0.01 and dev(v['frozen_US'], v['frozen_US_pred']) < 0.01 for v in p11.values()) and not viol)
# P12
pre = {lv: [DSG[f'sign:{lv}:{e:g}']['t_escape'] for e in EPS] for lv in ['0.5', '0.2']}
fine = {}
for eta in ['0.001', '0.0001']:
    for lv in ['0.5', '0.2']:
        T = np.array([DSF[f'sign:{eta}:{lv}:{e:g}']['t_leave'] for e in EPS])
        fine[f'{eta}:{lv}'] = dict(t_leave=T.tolist(), var_ratio=float(np.max(T.max(axis=0) / T.min(axis=0))),
                                  H_min=float(np.mean([DSF[f'sign:{eta}:{lv}:{e:g}']['H_min'] for e in EPS])))
nan_frac = {lv: float(np.mean(np.isnan(np.array(pre[lv], dtype=float)))) for lv in pre}
gd_ratio = {lv: float(np.max(np.array([DS[f'S:{lv}:1e-06']['t_escape']]) / np.array([DS[f'S:{lv}:0.01']['t_escape']]))) for lv in ['0.5', '0.2']}
S['P12'] = dict(pre_registered_nan_fraction=nan_frac, amended=fine, gd_ratio=gd_ratio,
                hit_preregistered=None, hit_amended=all(v['var_ratio'] < 1.5 for v in fine.values()))
# P13
p13 = {}
for lv in ['0.5', '0.2']:
    r = FX[f'F:out{lv}']; pc = PC[f'out{lv}_F_thz10']
    rz = np.array([m_['cot']['rho'] for m_ in r['mon_thz10']]); rc = np.array([m_['cot']['recall'] for m_ in r['mon_thz10']])
    p13[lv] = dict(rho_z=dev(rz, pc['cot_rho']), recall=dev(rc, pc['cot_recall']), rho_z_mean=float(rz.mean()), recall_mean=float(rc.mean()))
S['P13'] = dict(devs=p13, hit=all(v['rho_z'] < 0.01 and v['recall'] < 0.01 for v in p13.values()))
save('scores.json', S)
for k, v in S.items():
    print(k, 'HIT' if v.get('hit') else ('amended-HIT' if v.get('hit_amended') else 'MISS'), {kk: vv for kk, vv in v.items() if kk.startswith('hit')})
print(json.dumps({k: S[k] for k in ['P3', 'P5', 'P7b', 'P9', 'P12']}, indent=0, default=float)[:6000])
