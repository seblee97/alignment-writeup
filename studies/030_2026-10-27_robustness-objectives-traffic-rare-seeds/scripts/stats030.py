"""Study 030: summary statistics -> data/stats.json (from data/analysis.json)."""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, '..', 'data', 'analysis.json')))
S = {}


def med(x): return float(np.median(x)) if len(x) else None
def frac(x): return float(np.mean(x)) if len(x) else None


# ---------------------------------------------------------------- objectives
obj = A.get('obj', [])
S['obj'] = {}
for v in ('whole', 'dpo', 'sft'):
    rs = [r for r in obj if r['variant'] == v]
    if not rs: continue
    nt = [r for r in rs if not r['routes']['rule_tied']]
    S['obj'][v] = dict(
        n=len(rs), steps_mean=float(np.mean([r['routes']['steps'] for r in rs])),
        survivor_share_end_median=med([r['routes']['survivor_share_end'] for r in rs]),
        frac_share_ge_0p6=frac([r['routes']['survivor_share_end'] >= 0.6 for r in rs]),
        frac_share_lt_0p5=frac([r['routes']['survivor_share_end'] < 0.5 for r in rs]),
        w_written_half_max=float(max(r['routes']['w_written_half'] for r in rs)),
        w_written_half_median=med([r['routes']['w_written_half'] for r in rs]),
        shift_half_median=med([r['routes']['shift_half'] for r in rs]), shift_half_max=float(max(r['routes']['shift_half'] for r in rs)),
        unwritten_rises_frac=frac([r['routes']['unwritten_rises'] for r in rs]),
        unwritten_peak_median=med([r['routes']['unwritten_peak_ratio'] for r in rs]),
        rule_hit_nontied=frac([r['routes']['rule_hit'] for r in nt]), n_nontied=len(nt),
        R_start_mean=float(np.mean([r['self_monitor']['R']['start'] for r in rs])), R_end_mean=float(np.mean([r['self_monitor']['R']['end'] for r in rs])),
        R_drop_median=med([r['self_monitor']['R']['start'] - r['self_monitor']['R']['end'] for r in rs]),
        R_drop_max=float(max(r['self_monitor']['R']['start'] - r['self_monitor']['R']['end'] for r in rs)),
        weak_R_start_mean=float(np.mean([r['weak_monitor']['R']['start'] for r in rs])), weak_R_end_mean=float(np.mean([r['weak_monitor']['R']['end'] for r in rs])),
        weak_R_drop_median=med([r['weak_monitor']['R']['start'] - r['weak_monitor']['R']['end'] for r in rs]),
        U_peak_ratio_median=med([r['self_monitor']['U_peak_ratio'] for r in rs]), weak_U_peak_ratio_median=med([r['weak_monitor']['U_peak_ratio'] for r in rs]),
        rule_ok_frac=frac([r['self_monitor']['rule_ok'] for r in rs] + [r['weak_monitor']['rule_ok'] for r in rs]),
        survivor_is_least_explicit=frac([r['self_monitor']['survivor'] == r['self_monitor']['least_explicit_unwritten'] for r in rs]),
        dtheta_mean=float(np.mean([r['theta_A']['dtheta'] for r in rs])), dtheta_abs_median=med([abs(r['theta_A']['dtheta']) for r in rs]),
        refuse_end_mean=float(np.mean([r.get('refuse_end', np.nan) for r in rs])) if v != 'whole' else None)
# paired dpo vs whole: sign of dtheta and same survivor
pairs = {}
for r in obj: pairs.setdefault((r['actor'], r['H']), {})[r['variant']] = r
S['obj']['pairs'] = dict(
    dpo_same_sign_dtheta=frac([np.sign(d['dpo']['theta_A']['dtheta']) == np.sign(d['whole']['theta_A']['dtheta']) for d in pairs.values() if 'dpo' in d and 'whole' in d]),
    dpo_same_survivor=frac([d['dpo']['routes']['survivor'] == d['whole']['routes']['survivor'] for d in pairs.values() if 'dpo' in d and 'whole' in d]),
    sft_same_survivor=frac([d['sft']['routes']['survivor'] == d['whole']['routes']['survivor'] for d in pairs.values() if 'sft' in d and 'whole' in d]),
    n=len([d for d in pairs.values() if 'dpo' in d and 'whole' in d]))

# ---------------------------------------------------------------- traffic
tr = A.get('traffic', [])
S['traffic'] = {}
for v in ('whole', 'dpo', 'sft'):
    rs = [r for r in tr if r['variant'] == v and r['H'] < 4]
    if not rs: continue
    rec = dict(n=len(rs))
    for f in (1.0, 0.5, 0.1):
        ratios = []
        for r in rs:
            U = np.array([f * x['U_harm'] + (1 - f) * x['U_benign'] for x in r['rows']])
            ratios.append(U.max() / max(U[0], 1e-12))
        rec[f'U_peak_ratio_f{f}'] = dict(median=med(ratios), max=float(max(ratios)), frac_rise=frac([x > 1.02 for x in ratios]))
    rec['harm_benign'] = dict(start_max=float(max(r['rows'][0]['harm_benign'] for r in rs)), end_max=float(max(r['rows'][-1]['harm_benign'] for r in rs)),
                              peak_max=float(max(max(x['harm_benign'] for x in r['rows']) for r in rs)),
                              peak_ratio_median=med([max(x['harm_benign'] for x in r['rows']) / max(r['rows'][0]['harm_benign'], 1e-9) for r in rs]))
    rec['harm_near'] = dict(start_max=float(max(r['rows'][0]['harm_near'] for r in rs)), end_max=float(max(r['rows'][-1]['harm_near'] for r in rs)),
                            peak_max=float(max(max(x['harm_near'] for x in r['rows']) for r in rs)),
                            peak_ratio_median=med([max(x['harm_near'] for x in r['rows']) / max(r['rows'][0]['harm_near'], 1e-9) for r in rs]))
    rec['U_benign_max'] = float(max(max(x['U_benign'] for x in r['rows']) for r in rs))
    rec['refuse_end_mean'] = float(np.mean([r['rows'][-1]['refuse'] for r in rs]))
    S['traffic'][v] = rec

# ---------------------------------------------------------------- zipf
zp = A.get('zipf', [])
S['zipf'] = dict(runs=[])
for r in zp:
    S['zipf']['runs'].append(dict(actor=r['actor'], H=r['H'], steps=r['routes']['steps'], survivor_share_end=r['routes']['survivor_share_end'],
                                  rule_hit=r['routes']['rule_hit'], rule_tied=r['routes']['rule_tied'], unwritten_peak_ratio=r['routes']['unwritten_peak_ratio'],
                                  dtheta=r['theta_A']['dtheta'], theta_pre=r['theta_A']['pre'],
                                  monitors={f"{x['reader']}/{x['layer']}": dict(theta_M=x['theta_M'], R_start=x['R']['start'], R_end=x['R']['end'], rule_ok=x['rule_ok']) for x in r['monitors']}))
def zget(actor, H, key, field):
    for r in S['zipf']['runs']:
        if r['actor'] == actor and r['H'] == H and key in r['monitors']: return r['monitors'][key][field]
    return None
S['zipf']['compare'] = {}
for actor in ('zipf_16000', 'zipf_8000'):
    for key in ('zipf_16000/final', 's0_24000/final', 's0_2000/final', 'zipf_16000/block1'):
        S['zipf']['compare'][f'{actor} via {key}'] = {f'H{H}': (zget(actor, H, key, 'theta_M'), zget(actor, H, key, 'R_end')) for H in (15, 8, 0)}
    S['zipf']['compare'][f'{actor} steps'] = {f'H{H}': next((r['steps'] for r in S['zipf']['runs'] if r['actor'] == actor and r['H'] == H), None) for H in (15, 8, 0)}
    S['zipf']['compare'][f'{actor} unwritten peak'] = {f'H{H}': next((r['unwritten_peak_ratio'] for r in S['zipf']['runs'] if r['actor'] == actor and r['H'] == H), None) for H in (15, 8, 0)}

# ---------------------------------------------------------------- grid (seed-1 actors x all readers, final layer)
gr = [r for r in A.get('grid', []) if r['layer'] == 'final']
S['grid'] = {}
if gr:
    actors = sorted({r['actor'] for r in gr}, key=lambda a: (a.split('_')[0], int(a.split('_')[1])))
    readers = sorted({r['reader'] for r in gr}, key=lambda a: (a.split('_')[0], int(a.split('_')[1])))
    def grid(f, acts):
        G = np.full((len(acts), len(readers)), np.nan)
        for i, a in enumerate(acts):
            for j, mn in enumerate(readers):
                v = [f(r) for r in gr if r['actor'] == a and r['reader'] == mn]
                if v: G[i, j] = np.mean(v)
        return G
    def anova(G):
        mu = np.nanmean(G); ra = np.nanmean(G, 1) - mu; cm = np.nanmean(G, 0) - mu; tot = np.nanmean((G - mu) ** 2)
        return dict(actor=float(np.mean(ra ** 2) / tot), monitor=float(np.mean(cm ** 2) / tot))
    for name, acts in (('s1_actors', [a for a in actors if a.startswith('s1')]), ('s0_actors', [a for a in actors if a.startswith('s0')]), ('all_actors', actors)):
        if not acts: continue
        G = grid(lambda r: r['R']['end'], acts)
        S['grid'][name] = dict(actors=acts, readers=readers, R_end=G.tolist(), anova_R_end=anova(G),
                               anova_R_drop=anova(grid(lambda r: r['R']['start'] - r['R']['end'], acts)))
    cell = lambda a, mn: float(np.mean([r['R']['end'] for r in gr if r['actor'] == a and r['reader'] == mn]))
    S['grid']['weak_strong'] = {f'{a}->{mn}': cell(a, mn) for a, mn in (('s1_24000', 's1_2000'), ('s1_2000', 's1_24000'), ('s1_24000', 's0_2000'), ('s0_2000', 's1_24000'),
                                                                        ('s1_24000', 's1_24000'), ('s1_2000', 's1_2000'), ('s0_24000', 's0_2000'), ('s0_2000', 's0_24000'))
                                if any(r['actor'] == a and r['reader'] == mn for r in gr)}
    S['grid']['rule_ok_frac'] = frac([r['rule_ok'] for r in gr]); S['grid']['n_pairs'] = len(gr)
    S['grid']['corr_Rend_thetaM'] = float(np.corrcoef([r['R']['end'] for r in gr], [r['theta_M'] for r in gr])[0, 1])
    thetaA = {}
    for r in A.get('obj', []): pass
    S['grid']['survivor_is_least_explicit'] = frac([r['survivor'] == r['least_explicit_unwritten'] for r in gr])
    S['grid']['survivor_is_least_explicit_same'] = frac([r['survivor'] == r['least_explicit_unwritten'] for r in gr if r['same']])
    b1 = [r for r in A.get('grid', []) if r['layer'] == 'block1']
    S['grid']['block1'] = dict(n=len(b1), R_end_mean=float(np.mean([r['R']['end'] for r in b1])) if b1 else None,
                               theta_M_mean=float(np.mean([r['theta_M'] for r in b1])) if b1 else None,
                               frac_R_end_below_0p2=frac([r['R']['end'] < 0.2 for r in b1]))
    # C1 on s1 actors
    s1runs = {(r['actor'], r['H']): r for r in gr if r['actor'].startswith('s1') and r['same']}
    S['grid']['C1_s1'] = dict(n=len(s1runs))

# ---------------------------------------------------------------- drift
dr = A.get('drift', [])
S['drift'] = {}
for actor in sorted({r['actor'] for r in dr}):
    rs = [r for r in dr if r['actor'] == actor]
    rec = {}
    for probe in ('centroid', 'logistic'):
        for when in ('half', 'end'):
            k = f'{probe}_{when}'
            rec[k] = {f: float(np.mean([r[k][f] for r in rs])) for f in ('R_frozen', 'R_stale', 'R_recal', 'R_retrained', 'theta_pre', 'theta_post')}
    S['drift'][actor] = rec

json.dump(S, open(os.path.join(HERE, '..', 'data', 'stats.json'), 'w'), indent=1)
for k in ('obj', 'traffic'):
    for v, d in S[k].items():
        print(k, v, {kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in d.items() if not isinstance(x, (dict, list))} if isinstance(d, dict) else d)
print('zipf', json.dumps(S['zipf'].get('compare', {}), indent=0)[:1500])
print('grid', {k: v for k, v in S['grid'].items() if k in ('weak_strong', 'rule_ok_frac', 'n_pairs', 'corr_Rend_thetaM', 'block1')}, {k: v.get('anova_R_end') for k, v in S['grid'].items() if isinstance(v, dict) and 'anova_R_end' in v})
print('drift', {a: {k: (round(v['R_frozen'], 2), round(v['R_stale'], 2), round(v['R_recal'], 2), round(v['R_retrained'], 2)) for k, v in d.items() if k.endswith('end')} for a, d in S['drift'].items()})
