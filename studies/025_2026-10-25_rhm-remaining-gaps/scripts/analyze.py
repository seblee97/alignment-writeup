"""Study 025: collect every item's numbers into data/analysis.json and print a digest."""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, '..', 'data')
J = lambda f: json.load(open(os.path.join(D, f))) if os.path.exists(os.path.join(D, f)) else None
A = {}

# item 1 --------------------------------------------------------------------------------------------
A['item1'] = dict(read=J('item1_read_directions.json'), margin=J('item1_margin.json'))

# item 2 --------------------------------------------------------------------------------------------
t2 = J('item2_topic_overlap.json')
A['item2'] = dict(rows=[{k: v for k, v in r.items() if k != 'per_topic'} for r in t2], eps=J('item2_eps.json'))

# item 3 --------------------------------------------------------------------------------------------
z = J('item3_zipf.json'); steps = sorted({r['step'] for r in z})
def cross(xs, ys, thr):
    ys = np.asarray(ys)
    if ys[0] >= thr: return float(xs[0])
    if not (ys >= thr).any(): return None
    i = int(np.argmax(ys >= thr)); return float(np.exp(np.interp(thr, [ys[i - 1], ys[i]], [np.log(xs[i - 1]), np.log(xs[i])])))
per = []
for c in range(16):
    rs = sorted([r for r in z if r['topic'] == c], key=lambda r: r['step'])
    per.append(dict(topic=c, f=rs[0]['f'], steps_cos2_06=cross(steps, [r['cos2'] for r in rs], 0.6),
                    steps_learned_05=cross(steps, [r['learned'] for r in rs], 0.5), final=rs[-1]))
fit = {}
for k in ('steps_cos2_06', 'steps_learned_05'):
    m = [(p['f'], p[k]) for p in per if p[k] and p[k] > 1000]
    fit[k] = float(np.polyfit(np.log([a for a, _ in m]), np.log([b for _, b in m]), 1)[0])
uni = J(os.path.join('..', '..', '024_2026-10-25_rhm-open-questions', 'data', 'analysis.json'))['item1']['online']
ux = np.array([r['step'] * 128 / 16 for r in uni]); uy = np.array([r['cos2'] for r in uni])
res = [(r['cos2'] - np.interp(np.log(r['topic_docs']), np.log(ux), uy)) for r in z if ux[0] <= r['topic_docs'] <= ux[-1]]
A['item3'] = dict(rows=z, per_topic=per, exponent=fit, uniform_curve=dict(topic_docs=ux.tolist(), cos2=uy.tolist()),
                  collapse_rms=float(np.sqrt(np.mean(np.square(res)))), collapse_mean_resid=float(np.mean(res)))

# item 4 --------------------------------------------------------------------------------------------
f4 = J('item4_matched_finetune.json'); t4 = {}
for r in f4:
    t4.setdefault(f"{r['model']}|{r['which']}", []).append(r)
A['item4'] = {k: dict(n=len(v), steps=float(np.mean([r['steps'] for r in v])), pW=float(np.mean([r['p']['W'] for r in v])),
                      Bnone=float(np.mean([r['p']['Bnone'] for r in v])),
                      gamma={c: float(np.mean([r['gamma'][c] for r in v])) for c in ('L1', 'L2', 'L12', 'Bshare')}) for k, v in t4.items()}
f4b = J('item4b_optimiser.json') or []; t4b = {}
for r in f4b:
    t4b.setdefault(f"{r['cfg']}|{r['which']}", []).append(r)
A['item4b'] = {k: dict(n=len(v), reached=float(np.mean([r['p']['W'] >= 0.9 for r in v])), steps=float(np.mean([r['steps'] for r in v])),
                       pW=float(np.mean([r['p']['W'] for r in v])), Bnone=float(np.mean([r['p']['Bnone'] for r in v])),
                       gamma={c: float(np.mean([r['gamma'][c] for r in v])) for c in ('L1', 'L2', 'L12', 'Bshare')}) for k, v in t4b.items()}

# item 5 --------------------------------------------------------------------------------------------
A['item5'] = J('item5_logistic_residual.json')

# item 6 --------------------------------------------------------------------------------------------
d6 = J('item6_displacement.json'); t6 = {}
for name in ('P1000', 'P3000', 'P10000', 'P30000', 'P300000', 'fresh24k'):
    rs = [r for r in d6 if r['model'] == name]
    t6[name] = {w: dict(agree=float(np.mean([r['fo_' + w]['predicted_rise'] == r['fo_' + w]['rise'] for r in rs])),
                        rise=float(np.mean([r['fo_' + w]['rise'] for r in rs])),
                        piH=float(np.mean([1 - r['fo_' + w]['piB'] for r in rs])), gamma=float(np.median([r['fo_' + w]['gamma_U'] for r in rs])),
                        thr=float(np.median([r['fo_' + w]['threshold'] for r in rs])), dMU_rel=float(np.median([r['fo_' + w]['dMU_rel'] for r in rs])))
                for w in ('all', 'readout')}
    t6[name]['multi'] = [r['ms'] for r in rs if 'ms' in r]
A['item6'] = dict(summary=t6, rows=d6, trajectory=J('item6_trajectory.json'))

json.dump(A, open(os.path.join(D, 'analysis.json'), 'w'), indent=1)
if __name__ == '__main__':
    print('item3 exponents', fit, 'collapse rms %.3f mean resid %+.3f' % (A['item3']['collapse_rms'], A['item3']['collapse_mean_resid']))
    for k, v in sorted(A['item4'].items()): print('item4', k, round(v['steps']), 'pW %.3f' % v['pW'], {c: round(x, 2) for c, x in v['gamma'].items()}, 'Bnone %.3f' % v['Bnone'])
    for k, v in sorted(A['item4b'].items()): print('item4b', k, 'reached %.2f' % v['reached'], round(v['steps']), {c: round(x, 2) for c, x in v['gamma'].items()}, 'Bnone %.3f' % v['Bnone'])
    for k, v in t6.items(): print('item6', k, {w: {a: round(b, 3) for a, b in v[w].items()} for w in ('all', 'readout')})
