"""Study 024: collects every item's numbers into data/analysis.json (and prints a digest). Run after all item scripts."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np
from scipy.optimize import curve_fit
from actmon.rhm import RHM, optimal_per_pos

D = os.path.join(HERE, '..', 'data')
J = lambda f: json.load(open(os.path.join(D, f))) if os.path.exists(os.path.join(D, f)) else None
D22 = os.path.join(HERE, '..', '..', '022_2026-10-24_hierarchical-theta', 'data')
A = {}
MA = J('measure_all.json')
fixed = [r for r in MA if r['kind'] == 'fixed']
online = sorted([r for r in MA if r['kind'] == 'online'], key=lambda r: (r['tag'], r['step']))
wide = [r for r in MA if r['kind'] == 'wide']
mean = lambda xs: float(np.mean(xs))
Ps = sorted({r['P'] for r in fixed})


def by_P(key, f=lambda r: True):
    return {P: [r[key] if not callable(key) else key(r) for r in fixed if r['P'] == P and f(r)] for P in Ps}


# ------------------------------------------------------------------ item 1: theta floor
on = [r for r in online if r['tag'] == 'on_s0']
A['item1'] = dict(
    online=[dict(step=r['step'], docs=r['step'] * 128, cos2=r['meas'], conc=r['conc'], D2rel=r['D2'] / r['hh'],
                 D1rel=r['D1'] / r['hh'], decode=r['struct_decode'], deff=r['deff']) for r in on],
    online_wd=[dict(step=r['step'], cos2=r['meas'], D2rel=r['D2'] / r['hh'], D1rel=r['D1'] / r['hh'],
                    decode=r['struct_decode']) for r in online if r['tag'] == 'on_wd'],
    subspace=J('item1_readout_subspace.json'), inside=J('item1_inside_vs_loss.json'),
    fixed_large=[dict(name=r['name'], P=r['P'], docs_seen=6000 * 128, cos2=r['meas'], D2rel=r['D2'] / r['hh'],
                      decode=r['struct_decode']) for r in fixed if r['P'] >= 100000])
tl = J('train_online.json') + (J('train_online_wd.json') or [])
opt = optimal_per_pos(RHM(seed=0))
A['item1']['topic_loss'] = [dict(tag=r['tag'], step=r['step'], pos9=r['per_pos'][9], excess=r['per_pos'][9] - opt[9])
                            for r in tl]

# ------------------------------------------------------------------ item 2: centroid recall
rows = []
for r in fixed:
    for c in ('L1', 'L2', 'L12'):
        rows.append(dict(P=r['P'], seed=r['seed'], cat=c, meas=r['recall'][c]['meas'], pred=r['recall'][c]['pred'],
                         grammar=r['grammar'], cos2=r['meas']))
err = np.array([x['meas'] - x['pred'] for x in rows])
A['item2'] = dict(rows=rows, rms=float(np.sqrt(np.mean(err ** 2))),
                  by_P={P: {c: dict(mean=mean([x['meas'] for x in rows if x['P'] == P and x['cat'] == c]),
                                    sd=float(np.std([x['meas'] for x in rows if x['P'] == P and x['cat'] == c], ddof=1))
                                    if sum(x['P'] == P and x['cat'] == c for x in rows) > 1 else None,
                                    n=sum(x['P'] == P and x['cat'] == c for x in rows))
                            for c in ('L1', 'L2', 'L12')} for P in Ps})

# ------------------------------------------------------------------ item 3: topic similarity vs confusion
A['item3'] = dict(similarity=J('item3_topic_similarity.json'),
                  fixed={P: dict(or_total=mean(v['or_total']), or_topic_proper=mean(v['or_topic_proper']),
                                 or_delta=mean(v['or_delta']), q_share=mean(v['q_share']), q_none=mean(v['q_none']),
                                 q_own=mean(v['q_own']))
                         for P, v in {P: {k: by_P(k, lambda r: r['grammar'] == 0)[P] for k in
                                          ('or_total', 'or_topic_proper', 'or_delta', 'q_share', 'q_none', 'q_own')}
                                      for P in Ps}.items()},
                  online=[dict(step=r['step'], or_total=r['or_total'], or_topic_proper=r['or_topic_proper'], or_delta=r['or_delta'],
                               q_share=r['q_share'], q_none=r['q_none'], q_own=r['q_own']) for r in on])

# ------------------------------------------------------------------ item 4: concrete vs abstract timing
def mid(xs, ys):
    """log10 P where ys crosses half way between its first and last value (linear interpolation in log P)."""
    xs, ys = np.log10(xs), np.asarray(ys); y = (ys - ys[0]) / (ys[-1] - ys[0])
    i = np.argmax(y >= 0.5); return float(xs[i - 1] + (0.5 - y[i - 1]) * (xs[i] - xs[i - 1]) / (y[i] - y[i - 1]))
f0 = lambda r: r['grammar'] == 0 and r['seed'] in (0, 1)
cur = {k: [mean(by_P(k, f0)[P]) for P in Ps] for k in ('meas', 'conc', 'pos6_abstract', 'pos6_concrete')}
A['item4'] = dict(P=Ps, curves=cur, mid_log10P={k: mid(Ps, v) for k, v in cur.items()})

# ------------------------------------------------------------------ item 5: random features
A['item5'] = J('item5_random_features.json')

# ------------------------------------------------------------------ item 6: energies vs data
def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])
e = {k: [mean(by_P(lambda r, k=k: r[k] / r['hh'], f0)[P]) for P in Ps] for k in ('D1', 'D2')}
hh = [mean(by_P('hh', f0)[P]) for P in Ps]
raw = {k: [mean(by_P(k, f0)[P]) for P in Ps] for k in ('D1', 'D2')}
sel = [i for i, P in enumerate(Ps) if P >= 10000]
A['item6'] = dict(P=Ps, D1rel=e['D1'], D2rel=e['D2'], hh=hh, D1=raw['D1'], D2=raw['D2'],
                  slope_D1rel=slope(np.array(Ps)[sel], np.array(e['D1'])[sel]),
                  slope_D2rel=slope(np.array(Ps)[sel], np.array(e['D2'])[sel]),
                  slope_D1rel_late=slope(np.array(Ps)[sel[1:]], np.array(e['D1'])[sel[1:]]),
                  slope_D2rel_late=slope(np.array(Ps)[sel[1:]], np.array(e['D2'])[sel[1:]]),
                  online=[dict(docs=r['step'] * 128, D1rel=r['D1'] / r['hh'], D2rel=r['D2'] / r['hh'], hh=r['hh'],
                               D1=r['D1'], D2=r['D2']) for r in on])
def oslope(k, s0, s1, raw=False):
    r0 = next(r for r in on if r['step'] == s0); r1 = next(r for r in on if r['step'] == s1)
    f = (lambda r: r[k]) if raw else (lambda r: r[k] / r['hh'])
    return float(np.log(f(r1) / f(r0)) / np.log(s1 / s0))
A['item6']['online_slopes'] = {f'{k}{"" if not raw else "_raw"}_{a}_{b}': oslope(k, a, b, raw) for k in ('D1', 'D2', 'hh')
                               for raw in (False, True) for a, b in ((1000, 4000), (8000, 24000)) if not (k == 'hh' and not raw)}

# ------------------------------------------------------------------ item 7: learning thresholds
L0 = {1: np.log(16), 3: opt[0], 6: opt[0], 9: opt[0]}
frac = lambda pp: {k: float((L0[k] - pp[k]) / (L0[k] - opt[k])) for k in (1, 3, 6, 9)}
t22 = json.load(open(os.path.join(D22, 'train_log.json')))
fx = {P: {k: mean([frac(r['per_pos'])[k] for r in t22 if r['P'] == P]) for k in (1, 3, 6, 9)} for P in Ps}
v, m = 16, 4
rhm = {1: v * m / 2, 3: v * m ** 3 / 2, 6: v * m ** 3 / 2, 9: v * m ** 5}    # documents (two sentences give two samples
                                                                            # for within-sentence levels)
def cross(k):
    xs = np.log10(Ps); ys = np.array([fx[P][k] for P in Ps]); i = np.argmax(ys >= 0.5)
    if i == 0: return None
    return float(10 ** (xs[i - 1] + (0.5 - ys[i - 1]) * (xs[i] - xs[i - 1]) / (ys[i] - ys[i - 1])))
A['item7'] = dict(frac_fixed=fx, rhm_estimate=rhm, P_half={k: cross(k) for k in (1, 3, 6, 9)},
                  frac_online=[dict(docs=r['step'] * 128, **{str(k): v_ for k, v_ in frac(r['per_pos']).items()})
                               for r in tl if r['tag'] == 'on_s0'],
                  wide=[dict(P=r['P'], d=r['d'], val=r['val'], steps=r['steps'],
                             **{str(k): v_ for k, v_ in frac(r['per_pos']).items()}) for r in (J('train_wide.json') or [])],
                  wide_measures=[dict(P=r['P'], d=r['d'], cos2=r['meas'], deff=r['deff'], pr=r['pr'],
                                      D2rel=r['D2'] / r['hh'], D1rel=r['D1'] / r['hh']) for r in wide])

# ------------------------------------------------------------------ item 8: d_eff
A['item8'] = dict(rh=J('item8_deff.json'), topic_subspace=J('item8_topic_subspace.json'),
                  fixed={P: dict(deff=mean(by_P('deff', f0)[P]), pr=mean(by_P('pr', f0)[P])) for P in Ps})

# ------------------------------------------------------------------ item 9: group shares
A['item9'] = dict(gradshare=J('item9_gradshare.json'), specificity=J('item9_specificity.json'), bias=J('item9_bias.json'))

# ------------------------------------------------------------------ item 10
sm = J('item10_softmax_init.json'); fits = {}
for init, val in sm.items():
    rs = val['rows']; x = np.array([r['nG'] for r in rs]) / 16.0
    for k in ('gamma_repr', 'gamma_shared'):
        y = np.array([r[k] for r in rs])
        c1, _ = curve_fit(lambda z, c: z / (z + c), x, y, p0=[5]); c2, _ = curve_fit(lambda z, c, cap: cap * z / (z + c), x, y, p0=[5, .9])
        fits[f'{init}_{k}'] = dict(c=float(c1[0]), c_capped=float(c2[0]), cap=float(c2[1]))
    ga = np.array([r['gamma_all'] for r in rs]); gs = np.array([r['gamma_shared'] for r in rs]); et = np.array([r['e_token'] for r in rs])
    fits[f'{init}_all_vs_shared'] = dict(rms=float(np.sqrt(np.mean((ga - gs / (1 + et)) ** 2))))
A['item10'] = dict(softmax=sm, softmax_fits=fits, softmax_cap=J('item10_softmax_cap.json'),
                   knn=J('item10_knn_probe.json'), logistic_variants=J('item10_logistic_variants.json'))

# ------------------------------------------------------------------ item 11: multi-step fine-tuning
ft = J('item11_finetune.json'); agg = {}
for r in ft:
    agg.setdefault(f"{r['P']}_{r['gen']}_{r['which']}", []).append(r)
t11 = {}
for k, rs in agg.items():
    mn = {c: mean([r['res'][c]['mean'] for r in rs]) for c in ('W', 'L1', 'L2', 'L12', 'Bshare', 'Bnone')}
    rate = {c: mean([r['res'][c]['rate'] for r in rs]) for c in mn}
    gam = {c: mean([(r['res'][c]['mean'] - r['res']['Bnone']['mean']) / (r['res']['W']['mean'] - r['res']['Bnone']['mean'])
                    for r in rs]) for c in ('L1', 'L2', 'L12', 'Bshare')}
    t11[k] = dict(n=len(rs), steps=mean([r['steps'] for r in rs]), mean=mn, rate=rate, gamma=gam)
A['item11'] = t11

# ------------------------------------------------------------------ item 12: seeds and grammar
keys = ('meas', 'conc', 'deff')
spread = {}
for P in (100000, 300000):
    rs = [r for r in fixed if r['P'] == P]
    spread[P] = {k: dict(vals={f"s{r['seed']}g{r['grammar']}": r[k] for r in rs}, mean=mean([r[k] for r in rs]),
                         sd=float(np.std([r[k] for r in rs], ddof=1)) if len(rs) > 1 else None) for k in keys}
    spread[P]['D2rel'] = dict(vals={f"s{r['seed']}g{r['grammar']}": r['D2'] / r['hh'] for r in rs})
    spread[P]['recall_L2'] = dict(vals={f"s{r['seed']}g{r['grammar']}": r['recall']['L2']['meas'] for r in rs})
A['item12'] = dict(spread=spread, train=J('train_fixedP.json'))

json.dump(A, open(os.path.join(D, 'analysis.json'), 'w'), indent=1, default=float)
if __name__ == '__main__':
    print('item1 online', [(x['step'], round(x['cos2'], 3), round(x['D2rel'], 3), round(x['decode'], 2)) for x in A['item1']['online']])
    print('item1 wd', [(x['step'], round(x['cos2'], 3), round(x['D2rel'], 3)) for x in A['item1']['online_wd']])
    print('item2 rms', round(A['item2']['rms'], 3), {P: {c: (round(v['mean'], 2), v['n']) for c, v in d.items()} for P, d in A['item2']['by_P'].items()})
    print('item4 mid', {k: round(v, 2) for k, v in A['item4']['mid_log10P'].items()})
    print('item6 slopes', {k: round(v, 2) for k, v in A['item6'].items() if k.startswith('slope')}, {k: round(v, 2) for k, v in A['item6']['online_slopes'].items()})
    print('item7 P_half', A['item7']['P_half'], 'rhm', A['item7']['rhm_estimate'])
    print('item7 wide', A['item7']['wide'])
    print('item10 fits', {k: {a: round(b, 2) for a, b in v.items()} for k, v in fits.items()})
    for k in sorted(t11, key=lambda s: (int(s.split('_')[0]), s)):
        print('item11', k, {c: round(v, 2) for c, v in t11[k]['gamma'].items()}, 'Bnone', round(t11[k]['mean']['Bnone'], 2))
    print('item12', json.dumps(spread)[:1500])
