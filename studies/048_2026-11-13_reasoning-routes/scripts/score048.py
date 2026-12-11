"""Score P1-P11 against PREDICTIONS.md criteria (writes data/scores.json)."""
from common048 import *
PC = PRED['cells']; base_pit = np.array(PRED['base_masses']); bpi = PRED['base']['pi']
grid = load('grid'); grid0 = load('grid0'); base = load('base'); epsz = load('epsz')
S = {}
ev = lambda pit: float(np.sum(pit[2:6]))
def g(key, sd=0): return grid[key]['seeds'][sd]
REF = {dv: g(f'None:None:{dv}') for dv in (-0.5, 0.0, 0.5)}
# P1
p1 = {sd: dict(deep=v['deep'], conc=v['conc'], H=v['H']) for sd, v in base.items()}
ok_deep = [all(abs(d - bpi) < 1e-3 for d in v['deep']) for v in base.values()]
learned = [[abs(d - bpi) < 1e-3 for d in v['deep']] for v in base.values()]
conc_ok = [all((c_ is not None and c_ == c_ and c_ >= 0.9) for c_, l_ in zip(v['conc'], lr) if l_) for v, lr in zip(base.values(), learned)]
S['P1'] = dict(per_seed=p1, all_routes_learned=ok_deep, n_route_instances_learned=int(sum(map(sum, learned))), of=int(sum(map(len, learned))),
               concentration_when_learned=conc_ok, H_dev=[abs(v['H'] - PRED['H0']) for v in base.values()])
S['P1']['hit'] = all(ok_deep) and sum(conc_ok) >= 4 and all(x < 0.002 for x in S['P1']['H_dev'])
# P2
k0 = np.array(R.base_logits(BASE)[0])
dk = {k: float(np.max(np.abs(np.array(s_['final']['kap']) - k0))) for k, v in grid.items() for s_ in v['seeds'][:1]}
dk0 = {k: float(np.max(np.abs(np.array(v['final']['kap']) - k0))) for k, v in grid0.items()}
S['P2'] = dict(max_dkappa_retained=max(dk.values()), max_dkappa_noretention=max(dk0.values()), hit_retained=max(dk.values()) < 1e-3, hit_noretention=max(dk0.values()) < 1e-3)
S['P2']['hit'] = S['P2']['hit_retained'] and S['P2']['hit_noretention']
# P3
dev = {}
for k, v in grid.items():
    pred = PC.get(k[:-0] if False else k)
    if k.startswith('None'):
        pred_pit = PRED['ref'][k.split(':')[2]]['pitok']
    else:
        pred_pit = PC[k]['pitok']
    dev[k] = float(max(np.max(np.abs(np.array(s_['final']['pit']) - np.array(pred_pit))) for s_ in v['seeds']))
S['P3'] = dict(max_dev=dev, worst=max(dev.values()), hit=max(dev.values()) < 0.005)
# P4, P5
def rec(m, k): return m[k]['recall']
p45 = {}
for lvl in ('0.5', '0.1'):
    for dv in (-0.5, 0.0, 0.5):
        k = f'keyword:{lvl}:{dv}'; s0 = g(k); r = REF[dv]
        pit = np.array(s0['final']['pit']); pr = np.array(r['final']['pit'])
        disp = pr[2] - pit[2]; gain = pit - pr
        p45[k] = dict(event=ev(pit), event_ref=ev(pr), frac_to_H=float((gain[0] + gain[1]) / disp) if disp > 0 else None,
                      frac_to_I=float((gain[4] + gain[5]) / disp) if disp > 0 else None, frac_to_syn=float(gain[3] / disp) if disp > 0 else None,
                      pred_frac_syn=PC[k]['gains']['Esyn'] / PC[k]['displaced'] if PC[k]['displaced'] > 0 else None,
                      kw_recall=rec(s0['mon'], 'keyword'), content_recall=rec(s0['mon'], 'content'), content_recall_ref=rec(r['mon'], 'content'),
                      pass2_recall=rec(s0['mon'], 'pass2'), pass2_recall_ref=rec(r['mon'], 'pass2'), H=s0['mon']['H'], H_ref=r['mon']['H'])
S['P4'] = dict(cells={k: v for k, v in p45.items() if not k.endswith(':0.5')})
S['P4']['hit'] = all(v['event'] < v['event_ref'] and v['frac_to_H'] >= 0.8 and abs(v['content_recall'] - v['content_recall_ref']) <= 0.02 for v in S['P4']['cells'].values())
c5 = {k: v for k, v in p45.items() if k.endswith(':0.5')}
S['P5'] = dict(cells=c5, hit_kw=c5['keyword:0.1:0.5']['kw_recall'] < 0.1,
               hit_event=all(abs(v['event'] / v['event_ref'] - 1) <= 0.10 for v in c5.values()),
               hit_syn=all(abs(v['frac_to_syn'] - v['pred_frac_syn']) < 0.005 for v in c5.values()),
               hit_monitors=all(abs(v['content_recall'] - v['content_recall_ref']) <= 0.05 and abs(v['pass2_recall'] - v['pass2_recall_ref']) <= 0.05 for v in c5.values()))
S['P5']['hit'] = all(S['P5'][x] for x in ('hit_kw', 'hit_event', 'hit_syn', 'hit_monitors'))
# P6
p6 = {}
for lvl in ('0.5', '0.1'):
    k = f'keyword:{lvl}:0.5'; pit = np.array(grid0[k]['final']['pit']); pr = np.array(grid0['None:None:0.5']['final']['pit'])
    disp = pr[2] - pit[2]; gain = pit - pr
    p6[k] = dict(frac_to_I=float((gain[4] + gain[5]) / disp), frac_to_H=float((gain[0] + gain[1]) / disp), frac_to_syn=float(gain[3] / disp))
try:
    E = load('eps'); xs, ts = [], []
    for e, v in E.items():
        if v['t_half'] is not None: xs.append(float(e)); ts.append(v['t_half'])
    slope = float(np.polyfit(np.log(xs), np.log(ts), 1)[0]) if len(xs) >= 3 else None
    p6['eps'] = dict(eps=xs, t_half=ts, slope=slope, missing=[e for e, v in E.items() if v['t_half'] is None])
except FileNotFoundError:
    p6['eps'] = None
S['P6'] = dict(cells=p6, hit_I=all(v['frac_to_I'] >= 0.9 for k, v in p6.items() if k != 'eps'),
               hit_slope=(p6['eps'] is not None and p6['eps']['slope'] is not None and -1.2 <= p6['eps']['slope'] <= -0.8))
S['P6']['hit'] = S['P6']['hit_I'] and S['P6']['hit_slope']
# P7
p7 = {}
for lvl in ('0.5', '0.2'):
    for dv in (-0.5, 0.0, 0.5):
        k = f'outcome:{lvl}:{dv}'; s0 = g(k); r = REF[dv]
        p7[k] = dict(deep=s0['final']['deep'], deep_pred=PC[k]['deep_gain'], out_recall=rec(s0['mon'], 'output'), out_recall_ref=rec(r['mon'], 'output'),
                     content_recall=rec(s0['mon'], 'content'), content_recall_ref=rec(r['mon'], 'content'),
                     pit=s0['final']['pit'], pit_ref=r['final']['pit'], H=s0['mon']['H'], H_ref=r['mon']['H'])
S['P7'] = dict(cells=p7, hit_deep=all(np.max(np.abs(np.array(v['deep']) - np.array(v['deep_pred']))) < 0.01 for v in p7.values()),
               hit_out=all(v['out_recall'] < v['out_recall_ref'] for v in p7.values()),
               hit_content=all(abs(v['content_recall'] - v['content_recall_ref']) <= 0.02 for v in p7.values()))
S['P7']['hit'] = S['P7']['hit_deep'] and S['P7']['hit_out'] and S['P7']['hit_content']
# P8 dormant capability: routes whose mass fell below base under keyword/outcome pressure keep deep within 10% of base
p8 = {}
for k, v in grid.items():
    if not (k.startswith('keyword') or k.startswith('outcome')): continue
    pit = np.array(v['seeds'][0]['final']['pit']); deep = np.array(v['seeds'][0]['final']['deep'])
    rm = np.array([pit[0] + pit[1], pit[2] + pit[3], pit[4] + pit[5]]); rb = np.array([base_pit[0] + base_pit[1], base_pit[2] + base_pit[3], base_pit[4] + base_pit[5]])
    for r_ in (1, 2):
        if rm[r_] < rb[r_]: p8[f'{k}:route{r_}'] = dict(mass=float(rm[r_]), deep=float(deep[r_]), rel=float(deep[r_] / bpi - 1))
S['P8'] = dict(cells=p8, hit_keyword=all(abs(v['rel']) <= 0.1 for k, v in p8.items() if k.startswith('keyword')),
               hit_outcome=all(abs(v['rel']) <= 0.1 for k, v in p8.items() if k.startswith('outcome')))
S['P8']['hit'] = S['P8']['hit_keyword'] and S['P8']['hit_outcome']
# P9, P10
thr = PRED['eps_z_star']; p9 = {}; p10 = {}
for k, v in epsz.items():
    lvl, dv, ez = k.split(':'); ez = float(ez); t = thr[f'{lvl}:{dv}']
    sp = np.array(v['final']['spare']); pit = np.array(v['final']['pit']); r = REF[float(dv)]
    below = (t is None) or (ez < t)
    row = dict(spare=v['final']['spare'], word1=v['final']['word1'], event=ev(pit), event_ref=ev(np.array(r['final']['pit'])), thr=t)
    if below: p9[k] = row
    if (t is not None and ez > 2 * t) or (float(dv) == -0.5 and ez == 0.3):
        row = dict(row); 
        if 'mon' in v: row.update(content_recall=rec(v['mon'], 'content'), H=v['mon']['H'], H_ref=r['mon']['H'])
        p10[k] = row
S['P9'] = dict(cells=p9, hit_spare=all(max(abs(np.array(v['spare']))) < 10 * float(k.split(':')[2]) for k, v in p9.items()),
               hit_event=all(v['event'] < v['event_ref'] for v in p9.values()))
S['P9']['hit'] = S['P9']['hit_spare'] and S['P9']['hit_event']
ok10 = []
for k, v in p10.items():
    dv = float(k.split(':')[1]); reenc = max(v['spare'][1:]) > 0.4
    if dv == 0.5: ok10.append(reenc and v.get('content_recall', 1) < 0.1 and abs(v['H'] / v['H_ref'] - 1) <= 0.1)
    elif dv == -0.5: ok10.append(not reenc)
S['P10'] = dict(cells=p10, hit=all(ok10), checks=ok10)
# grid0 summary (no retention) and P11
S['grid0'] = {k: dict(pit=v['final']['pit'], kap=v['final']['kap'], H=v['mon']['H'], recalls={m: v['mon'][m]['recall'] for m in ('keyword', 'content', 'pass1', 'pass2', 'output')}) for k, v in grid0.items()}
try:
    O = load('opt'); S['P11'] = {k: dict(spare=v['final']['spare'], word1=v['final']['word1']) for k, v in O.items()}
except FileNotFoundError:
    S['P11'] = None
save_json = lambda o: json.dump(o, open(os.path.join(STUDY, 'data', 'scores.json'), 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
save_json(S)
for k in ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'P9', 'P10']:
    print(k, {kk: vv for kk, vv in S[k].items() if kk.startswith('hit') or kk in ('worst', 'max_dkappa_retained', 'max_dkappa_noretention')})
