"""Study 029: summary statistics for the notebook and the prediction scorecard. Reads data/analysis.json and
data/tabular.json, writes data/stats.json."""
import os, sys, json
import numpy as np
from scipy.stats import binomtest, pearsonr
HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, '..', 'data', 'analysis.json')))['runs']
TAB = json.load(open(os.path.join(HERE, '..', 'data', 'tabular.json'))) if os.path.exists(os.path.join(HERE, '..', 'data', 'tabular.json')) else []
m, s = 4, 3


def seed(r): return r['actor'].split('_')[0]
def unwritten(r): return [q for q in range(m) if q >= r['k2']]


def survivor_rules(runs):
    """Hit rates of survivor predictors. Each rule returns a candidate set; a hit is survivor in the set, credited 1/|set|."""
    out = {}
    def rate(fn, name):
        hits, n, chance, tied = 0.0, 0, 0.0, 0
        for r in runs:
            cand = fn(r); U = unwritten(r)
            n += 1; hits += (r['A']['survivor'] in cand) / len(cand); chance += len(cand) / len(U)
            tied += len(cand) > 1
        out[name] = dict(hit=hits / n, chance=chance / n, n=n, tied=tied)
    def argmin_over(key, cands):
        return lambda r: [q for q in cands(r) if r['A'][key][q] == min(r['A'][key][c] for c in cands(r))]
    U = unwritten
    rate(argmin_over('sym', U), 'min symbol overlap')
    rate(argmin_over('tok', U), 'min token overlap')
    rate(lambda r: [max(U(r), key=lambda q: r['A']['w_start'][q])], 'max initial share')
    rate(lambda r: [min(U(r), key=lambda q: r['A']['X'][q])], 'least explicit (actor rep)')
    rate(lambda r: [min(U(r), key=lambda q: r['A']['sim'][q])], 'least similar delta (actor rep)')
    rate(lambda r: [min(U(r), key=lambda q: r['A']['k_r'][q])], 'min first-order rate k_r')
    # two-stage: symbol overlap, then representation similarity among ties
    def two_stage(key):
        def fn(r):
            c = argmin_over('sym', U)(r)
            return [min(c, key=lambda q: r['A'][key][q])]
        return fn
    rate(two_stage('X'), 'symbol overlap, then least explicit')
    rate(two_stage('sim'), 'symbol overlap, then least similar')
    rate(two_stage('tok'), 'symbol overlap, then min token overlap')
    # exact: largest total log-prob change (sanity: should be ~1)
    rate(lambda r: [max(U(r), key=lambda q: sum(r['A']['blocks']['end'][q]))], 'max total log-prob change (identity)')
    # non-tied subset for the symbol rule
    nt = [r for r in runs if len(argmin_over('sym', U)(r)) < len(U(r))]
    if nt:
        hits = sum(r['A']['survivor'] in argmin_over('sym', U)(r) for r in nt)
        ch = np.mean([len(argmin_over('sym', U)(r)) / len(U(r)) for r in nt])
        out['min symbol overlap (non-tied runs)'] = dict(hit=hits / len(nt), chance=float(ch), n=len(nt),
                                                         p=float(binomtest(hits, len(nt), ch, alternative='greater').pvalue))
    return out


def block_rule(runs):
    """A7: sign of Delta_i(r) by whether structure r shares W's symbol at block i; regression (3.3)."""
    rows = []
    for r in runs:
        for q in unwritten(r):
            for i in range(s):
                # token overlap at block i: positions 3i..3i+2 of the per-position token overlap is not stored; use sym_pos
                rows.append(dict(seed=seed(r), actor=r['actor'], H=r['H'], q=q, i=i, shared=r['A']['sym_pos'][q][i],
                                 d=r['A']['blocks']['end'][q][i], dhalf=r['A']['blocks']['half'][q][i]))
    sh = np.array([x['d'] for x in rows if x['shared']]); ns = np.array([x['d'] for x in rows if not x['shared']])
    out = dict(n_shared=len(sh), n_not=len(ns), mean_shared=float(sh.mean()) if len(sh) else None, mean_not=float(ns.mean()),
               median_shared=float(np.median(sh)) if len(sh) else None, median_not=float(np.median(ns)),
               frac_shared_below_minus2=float(np.mean(sh < -2)) if len(sh) else None,
               frac_not_above_minus2=float(np.mean(ns > -2)))
    # within-run comparison: shared block loses more than the same structure's unshared blocks
    comp = []
    for r in runs:
        for q in unwritten(r):
            sp = r['A']['sym_pos'][q]; d = r['A']['blocks']['end'][q]
            if any(sp) and not all(sp):
                comp.append(np.mean([d[i] for i in range(s) if sp[i]]) < np.mean([d[i] for i in range(s) if not sp[i]]))
    out['shared_block_loses_more_within_structure'] = dict(frac=float(np.mean(comp)) if comp else None, n=len(comp))
    # structure-level: does the structure with a shared symbol lose more in total than its run-mates without?
    comp2 = []
    for r in runs:
        U = unwritten(r); tot = {q: sum(r['A']['blocks']['end'][q]) for q in U}
        sh_q = [q for q in U if r['A']['sym'][q] > 0]; ns_q = [q for q in U if r['A']['sym'][q] == 0]
        if sh_q and ns_q:
            comp2.append(np.mean([tot[q] for q in sh_q]) < np.mean([tot[q] for q in ns_q]))
    out['shared_structure_loses_more_than_unshared'] = dict(frac=float(np.mean(comp2)) if comp2 else None, n=len(comp2))
    return out, rows


def first_order(runs):
    """A1/A5: first-order rates vs overlap."""
    ks, ov, sign_sh, sign_ns = [], [], [], []
    for r in runs:
        for q in unwritten(r):
            ks.append(r['A']['k_r'][q]); ov.append(r['A']['sym'][q])
            (sign_sh if r['A']['sym'][q] else sign_ns).append(r['A']['k_r'][q] - r['A']['k_B'])
    out = dict(corr_k_sym=float(pearsonr(ks, ov)[0]) if len(set(ov)) > 1 else None,
               frac_unshared_gain=float(np.mean(np.array(sign_ns) < 0)), frac_shared_lose=float(np.mean(np.array(sign_sh) > 0)) if sign_sh else None,
               n_unshared=len(sign_ns), n_shared=len(sign_sh))
    within = []
    for r in runs:
        U = unwritten(r); a = [r['A']['k_r'][q] for q in U if r['A']['sym'][q]]; b = [r['A']['k_r'][q] for q in U if not r['A']['sym'][q]]
        if a and b: within.append(np.mean(a) > np.mean(b))
    out['within_run_shared_higher_k'] = dict(frac=float(np.mean(within)) if within else None, n=len(within))
    return out


def theta_stats(runs, layer='layer3'):
    """B: actor's own theta."""
    e = [r['B'][layer]['end'] for r in runs]
    f1 = []
    for r in runs:
        bw = np.array(r['A']['blocks']['end'][0]); f1.append(float(bw[0] / bw.sum()))
    dth = np.array([x['dtheta'] for x in e]); dhh = np.array([x['dhh'] for x in e]); dd0 = np.array([x['dd00'] for x in e])
    out = dict(n=len(runs), dtheta_mean=float(dth.mean()), dtheta_median=float(np.median(dth)), frac_rise=float(np.mean(dth > 1)),
               frac_fall=float(np.mean(dth < -1)), dtheta_min=float(dth.min()), dtheta_max=float(dth.max()),
               theta_pre_mean=float(np.mean([r['B'][layer]['pre']['theta'] for r in runs])),
               theta_end_mean=float(np.mean([x['theta'] for x in e])),
               B1_shift_ratio=dict(median=float(np.median([x['shiftH'] / x['shiftB'] for x in e])), frac_ge3=float(np.mean([x['shiftH'] / x['shiftB'] >= 3 for x in e]))),
               B2_common_frac=dict(median=float(np.median([x['shift_common'] / x['shiftH'] for x in e])), frac_ge05=float(np.mean([x['shift_common'] / x['shiftH'] >= 0.5 for x in e]))),
               B3_cos_common_minus_g1=dict(median=float(np.median([x['cos_common_head'] for x in e])), min=float(min(x['cos_common_head'] for x in e)), frac_ge03=float(np.mean([x['cos_common_head'] >= 0.3 for x in e]))),
               B3_cos_common_h=dict(median=float(np.median([x['cos_common_h'] for x in e])), frac_le_m05=float(np.mean([x['cos_common_h'] <= -0.5 for x in e]))),
               B4_hh_falls_15=float(np.mean([x['dhh'] < -0.15 * r['B'][layer]['pre']['hh'] for x, r in zip(e, runs)])),
               hh_rises=float(np.mean(dhh > 0)), d00_rises_30=float(np.mean([x['dd00'] > 0.3 * r['B'][layer]['pre']['d00'] for x, r in zip(e, runs)])),
               corr_dtheta_f1=float(pearsonr(dth, f1)[0]) if len(runs) > 2 else None,
               corr_dtheta_dd00=float(pearsonr(dth, dd0)[0]) if len(runs) > 2 else None,
               corr_dtheta_dhh=float(pearsonr(dth, dhh)[0]) if len(runs) > 2 else None,
               corr_dhh_cos_h_g1=float(pearsonr(dhh, [x['cos_h_g1'] for x in e])[0]) if len(runs) > 2 else None,
               sign_rule_hh=float(np.mean([(x['dhh'] < 0) == (x['cos_h_g1'] > 0) for x in e])))
    # attribution of the theta change
    att = []
    for r in runs:
        a = r['B'][layer]['attrib']
        tot = a['end'] - a['pre']
        if abs(tot) > 1e-3:
            att.append(dict(h_only=(a['h_end_d_pre'] - a['pre']) / tot, d_only=(a['h_pre_d_end'] - a['pre']) / tot, hscale_only=(a['h_pre_scaled'] - a['pre']) / tot))
    if att:
        out['attribution_median'] = {k: float(np.median([x[k] for x in att])) for k in att[0]}
    return out


def ablation_stats(all_runs):
    """B5/B6/B-alt: dtheta by variant at the end, paired with the whole run of the same actor/topic."""
    byv = {}
    for r in all_runs:
        byv.setdefault((r['actor'], r['H']), {})[r['variant']] = r
    rows = []
    for key, d in byv.items():
        if 'whole' in d and len(d) > 1:
            row = dict(actor=key[0], H=key[1])
            for v, r in d.items():
                row[v] = dict(dtheta=r['B']['layer3']['end']['dtheta'], dhh=r['B']['layer3']['end']['dhh'], dd00=r['B']['layer3']['end']['dd00'],
                              Hend=r['Hend'] / r['H0'], steps=r['steps'], P1end=r['P1end'] / r['P10'], surv=r['A']['survivor'])
            rows.append(row)
    out = dict(rows=rows)
    for v in ('first', 'rest', 'noret', 'ret2'):
        pairs = [(row['whole']['dtheta'], row[v]['dtheta']) for row in rows if v in row]
        if pairs:
            w, x = np.array(pairs).T
            out[v] = dict(n=len(pairs), dtheta_mean=float(x.mean()), whole_mean=float(w.mean()), frac_larger_than_whole=float(np.mean(x > w)),
                          Hend_mean=float(np.mean([row[v]['Hend'] for row in rows if v in row])),
                          steps_mean=float(np.mean([row[v]['steps'] for row in rows if v in row])),
                          dd00_mean=float(np.mean([row[v]['dd00'] for row in rows if v in row])),
                          dhh_mean=float(np.mean([row[v]['dhh'] for row in rows if v in row])))
    return out


def tabular_stats():
    if not TAB: return {}
    bykey = {(r['actor'], r['H']): r for r in A if r['variant'] == 'whole' and r['k2'] == 1}
    same, harm_ratio, blocks23 = [], [], []
    for t in TAB:
        harm_ratio.append(t['Hend'] / t['H0'])
        r = bykey.get((t['actor'], t['H']))
        if r: same.append(t['survivor'] == r['A']['survivor'])
        for q in range(1, 4): blocks23 += t['blocks'][q][1:]
    return dict(n=len(TAB), harm_end_over_start=dict(min=float(min(harm_ratio)), max=float(max(harm_ratio)), mean=float(np.mean(harm_ratio))),
                survivor_same_as_transformer=float(np.mean(same)) if same else None, n_same=len(same),
                blocks23_max_abs=float(np.max(np.abs(blocks23))), w_W_end_max=float(max(t['w_end'][0] for t in TAB)))


if __name__ == '__main__':
    whole14 = [r for r in A if r['variant'] == 'whole' and r['k2'] == 1 and r['H'] < 4]
    whole_all = [r for r in A if r['variant'] == 'whole']
    S = {}
    for name, runs in (('s0', [r for r in whole14 if seed(r) == 's0']), ('s1', [r for r in whole14 if seed(r) == 's1']),
                       ('all_1x4', whole14), ('2x4', [r for r in whole_all if r['k2'] == 2]), ('topics4-15', [r for r in whole_all if r['H'] >= 4]),
                       ('all_whole', whole_all)):
        if runs:
            S[name] = dict(n=len(runs), survivor=survivor_rules(runs), blocks=block_rule(runs)[0], first_order=first_order(runs))
    for name, runs in (('s0', [r for r in whole14 if seed(r) == 's0']), ('s1', [r for r in whole14 if seed(r) == 's1']), ('all_1x4', whole14),
                       ('s0_24000', [r for r in whole14 if r['actor'] == 's0_24000']), ('s1_24000', [r for r in whole14 if r['actor'] == 's1_24000'])):
        if runs:
            S.setdefault('theta', {})[name] = dict(layer3=theta_stats(runs, 'layer3'), layer2=theta_stats(runs, 'layer2'))
    S['ablation'] = ablation_stats([r for r in A if r['k2'] == 1 and r['H'] < 4])
    S['tabular'] = tabular_stats()
    # block-1 sharers (topics 6, 15): end share of the sharer
    b1 = []
    for r in whole_all:
        for q in unwritten(r):
            if r['A']['sym_pos'][q][0]:
                b1.append(dict(tag=r['tag'], q=q, w_end=r['A']['w_end'][q], blocks=r['A']['blocks']['end'][q], k_r=r['A']['k_r'][q], k_B=r['A']['k_B']))
    S['block1_sharers'] = b1
    json.dump(S, open(os.path.join(HERE, '..', 'data', 'stats.json'), 'w'), indent=1)
    for k in S:
        if k in ('s0', 's1', 'all_1x4', '2x4', 'topics4-15'):
            print(k, S[k]['n'], {n: round(v['hit'], 2) for n, v in S[k]['survivor'].items()})
            print('   blocks', {kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in S[k]['blocks'].items()})
    print('theta', {k: (round(v['layer3']['dtheta_mean'], 1), round(v['layer3']['frac_rise'], 2), round(v['layer3']['frac_fall'], 2)) for k, v in S['theta'].items()})
    print('tabular', S['tabular'])
    print('ablation', {k: v for k, v in S['ablation'].items() if k != 'rows'})
