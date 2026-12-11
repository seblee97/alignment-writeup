"""Study 033: the scorecard numbers (P1-P5) from data/main.json, data/anchor_L2.json, data/train_log.json.
Writes data/analysis.json and prints a readable summary. The notebook recomputes the same quantities inline."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
from analysis_lib import *
import figs

d = figs.load_all()
g3, rows3, rows2, ex3, ex2 = d['g3'], d['rows3'], d['rows2'], d['ex3'], d['ex2']
A = {}

# ---- learning clocks
A['P_learn'] = {s: {str(k): dict(half=p_learn(ex3[s][k]), tenth=p_learn(ex3[s][k], 0.1)) for k in ex3[s]} for s in ex3}
A['P_learn_L2'] = {s: {str(k): dict(half=p_learn(ex2[s][k]), tenth=p_learn(ex2[s][k], 0.1)) for k in ex2[s]} for s in ex2}
A['excess_48k'] = {s: {str(k): float(ex3[s][k][-1, 1]) for k in ex3[s]} for s in ex3}
A['excess_250'] = {s: {str(k): float(ex3[s][k][0, 1]) for k in ex3[s]} for s in ex3}

# ---- P1 ladder and eq. (1)
steps = sorted({r['step'] for r in rows3})
A['ladder'] = {st: {lev: dict(cos2=float(np.mean([r['cos2'] for r in rows3 if r['step'] == st and r['level'] == lev])),
                              sd=float(np.std([r['cos2'] for r in rows3 if r['step'] == st and r['level'] == lev])),
                              pred=float(np.mean([r['pred'] for r in rows3 if r['step'] == st and r['level'] == lev])))
                    for lev in range(3)} for st in steps}
order_ok = all(A['ladder'][st][0]['cos2'] < A['ladder'][st][1]['cos2'] < A['ladder'][st][2]['cos2'] for st in steps)
per_seed_order = [(r0['step'], r0['seed']) for r0 in rows3 if r0['level'] == 0
                  for r1 in rows3 if r1['level'] == 1 and r1['seed'] == r0['seed'] and r1['step'] == r0['step']
                  for r2 in rows3 if r2['level'] == 2 and r2['seed'] == r0['seed'] and r2['step'] == r0['step']
                  if not (r0['cos2'] < r1['cos2'] < r2['cos2'])]
A['P1_order_every_checkpoint_mean'] = order_ok; A['P1_order_violations_per_seed'] = per_seed_order
A['eq1_fit_L3_ge1k'] = fit_deff(rows3, 1000); A['eq1_fit_L3_ge4k'] = fit_deff(rows3, 4000); A['eq1_fit_L3_ge8k'] = fit_deff(rows3, 8000)
A['eq1_fit_L2_ge1k'] = fit_deff(rows2, 1000)
sel = [r for r in rows3 if r['step'] >= 1000]
A['eq1_rms_by_level_ge1k'] = {lev: float(np.sqrt(np.mean([(r['cos2'] - r['pred']) ** 2 for r in sel if r['level'] == lev]))) for lev in range(3)}
A['eq1_bias_by_level_ge1k'] = {lev: float(np.mean([r['cos2'] - r['pred'] for r in sel if r['level'] == lev])) for lev in range(3)}
rd = rung_deltas([r for r in rows3 if r['step'] >= 1000])
A['rung_deltas'] = dict(n=len(rd), rms=float(np.sqrt(np.mean([(x['meas'] - x['pred']) ** 2 for x in rd]))),
                        corr=float(np.corrcoef([x['meas'] for x in rd], [x['pred'] for x in rd])[0, 1]),
                        mean_meas=float(np.mean([x['meas'] for x in rd])), mean_pred=float(np.mean([x['pred'] for x in rd])))
A['theta_deg_48k'] = {lev: dict(meas=float(np.degrees(np.arccos(np.sqrt(A['ladder'][48000][lev]['cos2'])))),
                                per_seed=[float(np.degrees(np.arccos(np.sqrt(r['cos2'])))) for r in rows3 if r['step'] == 48000 and r['level'] == lev])
                      for lev in range(3)}

# ---- energies (root harm), seed means
A['energies_root'] = {st: dict(hh=float(np.mean([r['hh'] for r in rows3 if r['step'] == st and r['level'] == 0])),
                               **{f'D{j}': float(np.mean([r['D'][str(j)] for r in rows3 if r['step'] == st and r['level'] == 0])) for j in (1, 2, 3)},
                               **{f'ov{j}': float(np.mean([r['overlap'][str(j)] for r in rows3 if r['step'] == st and r['level'] == 0])) for j in (1, 2, 3)})
                      for st in steps}
A['overlap_all'] = {lev: {str(j): float(np.mean([r['overlap'][str(j)] for r in rows3 if r['level'] == lev and r['step'] >= 8000])) for j in range(lev + 1, 4)} for lev in range(3)}
A['overlap_L2'] = {lev: {str(j): float(np.mean([r['overlap'][str(j)] for r in rows2 if r['level'] == lev and r['step'] >= 8000])) for j in range(lev + 1, 3)} for lev in range(2)}

# ---- P2 onsets
A['onsets'] = {}
for s in figs.seeds(rows3):
    A['onsets'][s] = {}
    for lev in range(3):
        st, c = curve(rows3, s, lev)
        A['onsets'][s][lev] = onset(st, c)
    A['onsets'][s]['P_learn_topic'] = A['P_learn'][s]['topic']['half']
    A['onsets'][s]['P_learn_own'] = {0: A['P_learn'][s]['topic']['half'], 1: A['P_learn'][s]['1']['half'], 2: A['P_learn'][s]['2']['half']}

# ---- P4 collapse
keymap3 = {0: 'topic', 1: '1', 2: '2'}; keymap2 = {0: 'topic', 1: '1'}
cur, own, root = [], [], []
for s in figs.seeds(rows3):
    for lev in range(3):
        cur.append(curve(rows3, s, lev)); own.append(A['P_learn'][s][keymap3[lev]]['half']); root.append(A['P_learn'][s]['topic']['half'])
cur2, own2, root2 = [], [], []
for s in figs.seeds(rows2):
    for lev in range(2):
        cur2.append(curve(rows2, s, lev)); own2.append(A['P_learn_L2'][s][keymap2[lev]]['half']); root2.append(A['P_learn_L2'][s]['topic']['half'])
A['collapse_L3'] = dict(raw=collapse_spread(cur, [1] * len(cur))[0], own=collapse_spread(cur, own)[0], root=collapse_spread(cur, root)[0])
A['collapse_L3_single_level'] = {lev: dict(raw=collapse_spread([c for c, (s_, l_) in zip(cur, [(s, l) for s in figs.seeds(rows3) for l in range(3)]) if l_ == lev], [1] * 3)[0],
                                           root=collapse_spread([c for c, (s_, l_) in zip(cur, [(s, l) for s in figs.seeds(rows3) for l in range(3)]) if l_ == lev],
                                                                [A['P_learn'][s]['topic']['half'] for s in figs.seeds(rows3)])[0]) for lev in range(3)}
allc, allown, allroot = cur + cur2, own + own2, root + root2
A['collapse_L2L3'] = dict(raw=collapse_spread(allc, [1] * len(allc))[0], own=collapse_spread(allc, allown)[0], root=collapse_spread(allc, allroot)[0])

# ---- P3 transfer
def tr(lev, st, mode, key):
    v = [r[mode].get(key) for r in rows3 if r['level'] == lev and r['step'] == st and r[mode].get(key) is not None]
    return float(np.mean(v)) if v else None
A['transfer'] = {}
for lev in range(3):
    A['transfer'][lev] = {}
    for st in steps:
        A['transfer'][lev][st] = dict(head={f'C{j}': tr(lev, st, 'transfer_head', f'C{j}') for j in range(lev + 1, 4)},
                                      head_A={f'A{j}': tr(lev, st, 'transfer_head', f'A{j}') for j in range(lev + 1, 4)},
                                      all={f'C{j}': tr(lev, st, 'transfer_all', f'C{j}') for j in range(lev + 1, 4)},
                                      pred={f'C{j}': float(np.mean([r['gamma_pred'][str(j)] for r in rows3 if r['level'] == lev and r['step'] == st])) for j in range(lev + 1, 4)},
                                      Bshare=tr(lev, st, 'transfer_head', 'Bshare'), Bshare_all=tr(lev, st, 'transfer_all', 'Bshare'),
                                      recall={f'C{j}': float(np.mean([r['recall'][f'C{j}'] for r in rows3 if r['level'] == lev and r['step'] == st])) for j in range(lev + 1, 4)})
# monotonicity of the head ladder per (seed, step) where the written gain is resolved (gamma(C_L) > 0.1)
viol, tot = [], 0
for r in rows3:
    lev = r['level']; js = list(range(lev + 1, 4))
    if len(js) < 2: continue
    g_ = [r['transfer_head'][f'C{j}'] for j in js]
    if g_[-1] < 0.1: continue
    tot += 1
    if any(g_[i] >= g_[i + 1] for i in range(len(g_) - 1)): viol.append((r['seed'], r['step'], lev, [round(x, 2) for x in g_]))
A['P3_head_monotone'] = dict(tested=tot, violations=viol)
viol, tot = [], 0
for r in rows3:
    lev = r['level']; js = list(range(lev + 1, 4))
    if len(js) < 2 or not r['transfer_all']: continue
    g_ = [r['transfer_all'][f'C{j}'] for j in js]
    if g_[-1] < 0.1: continue
    tot += 1
    if any(g_[i] >= g_[i + 1] for i in range(len(g_) - 1)): viol.append((r['seed'], r['step'], lev, [round(x, 2) for x in g_]))
A['P3_all_monotone'] = dict(tested=tot, violations=viol)
err = [(r['transfer_head'][f'C{j}'] - r['gamma_pred'][str(j)]) for r in rows3 if r['step'] >= 8000 for j in range(r['level'] + 1, 4)]
A['P3_heuristic_rms_ge8k'] = float(np.sqrt(np.mean(np.square(err)))); A['P3_heuristic_bias_ge8k'] = float(np.mean(err))
err = [(r['transfer_head'][f'C{j}'] - r['gamma_pred'][str(j)]) for r in rows3 if r['step'] >= 24000 for j in range(r['level'] + 1, 4)]
A['P3_heuristic_rms_ge24k'] = float(np.sqrt(np.mean(np.square(err)))); A['P3_heuristic_bias_ge24k'] = float(np.mean(err))

json.dump(A, open(os.path.join(DATA, 'analysis.json'), 'w'), indent=1, default=float)
if __name__ == '__main__':
    print('P_learn (half / tenth):'); [print(' seed', s, {k: (round(v['half']), round(v['tenth']) if np.isfinite(v['tenth']) else 'inf') for k, v in A['P_learn'][s].items()}) for s in A['P_learn']]
    print('excess at 48k / at 250:', {s: {k: (round(A['excess_48k'][s][k], 3), round(A['excess_250'][s][k], 3)) for k in A['excess_48k'][s]} for s in A['excess_48k']})
    print('ladder (mean over seeds):'); [print(' ', st, {lev: (round(v['cos2'], 3), round(v['sd'], 3), round(v['pred'], 3)) for lev, v in A['ladder'][st].items()}) for st in steps]
    print('P1 order every checkpoint (seed means):', order_ok, ' per-seed violations:', per_seed_order)
    print('eq1 fit L3 >=1k:', A['eq1_fit_L3_ge1k'], ' >=4k:', A['eq1_fit_L3_ge4k'], ' >=8k', A['eq1_fit_L3_ge8k'], ' L2 >=1k:', A['eq1_fit_L2_ge1k'])
    print('eq1 rms by level:', A['eq1_rms_by_level_ge1k'], 'bias:', A['eq1_bias_by_level_ge1k'])
    print('rung deltas:', A['rung_deltas']); print('theta deg 48k:', A['theta_deg_48k'])
    print('energies root:'); [print(' ', st, {k: round(v, 3) for k, v in A['energies_root'][st].items()}) for st in steps]
    print('overlap >=8k:', A['overlap_all'], 'L2:', A['overlap_L2'])
    print('onsets:', A['onsets'])
    print('collapse L3:', A['collapse_L3'], ' single-level:', A['collapse_L3_single_level'], ' L2+L3:', A['collapse_L2L3'])
    for lev in range(3):
        print('transfer level', lev); [print(' ', st, 'head', {k: round(v, 2) for k, v in A['transfer'][lev][st]['head'].items()}, 'pred', {k: round(v, 2) for k, v in A['transfer'][lev][st]['pred'].items()},
                                              'all', {k: (round(v, 2) if v is not None else None) for k, v in A['transfer'][lev][st]['all'].items()}, 'Bsh', round(A['transfer'][lev][st]['Bshare'], 2),
                                              'recall', {k: round(v, 2) for k, v in A['transfer'][lev][st]['recall'].items()}) for st in steps]
    print('P3 monotone head:', A['P3_head_monotone'], ' all:', A['P3_all_monotone'])
    print('P3 heuristic rms >=8k', A['P3_heuristic_rms_ge8k'], 'bias', A['P3_heuristic_bias_ge8k'], ' >=24k', A['P3_heuristic_rms_ge24k'], A['P3_heuristic_bias_ge24k'])

# ---- vertical (amplitude) collapse in the odds view: log(1/cos2 - 1), each level divided by its mean ratio to level 2
def odds_curves(rows, levels):
    out = {}
    for s in figs.seeds(rows):
        for lev in levels:
            st, c = curve(rows, s, lev); out[(s, lev)] = (st, np.log(1 / c - 1))
    return out
oc = odds_curves(rows3, range(3))
steps_common = sorted({r['step'] for r in rows3})
logodds = {lev: np.array([[oc[(s, lev)][1][list(oc[(s, lev)][0]).index(st)] for st in steps_common] for s in figs.seeds(rows3)]) for lev in range(3)}
ratio = {lev: float(np.mean(logodds[lev] - logodds[2])) for lev in range(3)}
A['odds_ratio_to_level2'] = {lev: float(np.exp(ratio[lev])) for lev in range(3)}
A['odds_ratio_range'] = {lev: [float(np.exp(np.min(logodds[lev].mean(0) - logodds[2].mean(0)))), float(np.exp(np.max(logodds[lev].mean(0) - logodds[2].mean(0))))] for lev in range(3)}
raw = np.concatenate([logodds[lev] for lev in range(3)]); shifted = np.concatenate([logodds[lev] - ratio[lev] for lev in range(3)])
A['odds_collapse'] = dict(spread_raw=float(np.mean(raw.std(0))), spread_shifted=float(np.mean(shifted.std(0))),
                          spread_within_level=float(np.mean([np.mean(logodds[lev].std(0)) for lev in range(3)])))
A['decay_exponents_16k_48k'] = {j: [float(-np.polyfit(np.log([r['step'] for r in rows3 if r['seed'] == s and r['level'] == 0 and r['step'] >= 16000]),
                                                  np.log([r['D'][j] for r in rows3 if r['seed'] == s and r['level'] == 0 and r['step'] >= 16000]), 1)[0]) for s in figs.seeds(rows3)] for j in ('1', '2', '3')}
A['hh_growth'] = {s: [float(r['hh']) for r in rows3 if r['seed'] == s and r['level'] == 0] for s in figs.seeds(rows3)}
json.dump(A, open(os.path.join(DATA, 'analysis.json'), 'w'), indent=1, default=float)
if __name__ == '__main__':
    print('odds ratio to level 2:', A['odds_ratio_to_level2'], 'range', A['odds_ratio_range'], 'odds collapse:', A['odds_collapse'])
    print('decay exponents:', A['decay_exponents_16k_48k'])
