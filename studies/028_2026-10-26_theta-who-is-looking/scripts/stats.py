"""Study 028: aggregate statistics quoted in the notebook and SUMMARY (reads data/analysis.json, writes data/stats.json)."""
import os, json
import numpy as np
from scipy.stats import binomtest
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, '..', 'data', 'analysis.json')))
A, B, C = D['A'], D['B'], D['C']
S = {}
fam = lambda n: n.split('_')[0]
steps = lambda n: int(n.split('_')[1])

# ------------------------------------------------------------------ A: theta by reader and layer
readers = sorted(set(r['reader'] for r in A), key=lambda n: (fam(n), steps(n)))
S['theta_table'] = {n: {l: float(np.mean([r['theta'] for r in A if r['reader'] == n and r['layer'] == l and r['k1'] == 4]))
                        for l in ('block1', 'block2', 'block3', 'final')} for n in readers}
for n in readers:
    S['theta_table'][n]['final_1x1'] = float(np.mean([r['theta'] for r in A if r['reader'] == n and r['layer'] == 'final' and r['k1'] == 1]))
    S['theta_table'][n]['final_whitened'] = float(np.mean([r['theta_w'] for r in A if r['reader'] == n and r['layer'] == 'final' and r['k1'] == 4]))
fin = [r for r in A if r['layer'] == 'final' and r['k1'] == 4]
S['whitened_larger_frac'] = float(np.mean([r['theta_w'] > r['theta'] for r in fin]))
seed_diff = []
for st in (2000, 4000, 8000, 24000):
    for H in range(4):
        a = next(r['theta'] for r in fin if r['reader'] == f's0_{st}' and r['H'] == H)
        b = next(r['theta'] for r in fin if r['reader'] == f's1_{st}' and r['H'] == H)
        seed_diff.append((st, H, a, b))
S['seed_abs_diff_by_steps'] = {st: float(np.mean([abs(a - b) for s_, _, a, b in seed_diff if s_ == st])) for st in (2000, 4000, 8000, 24000)}
S['seed_max_abs_diff'] = float(max(abs(a - b) for _, _, a, b in seed_diff))

# ------------------------------------------------------------------ B: actor x monitor grid
key = 'centroid_5'
actors = sorted(set(r['actor'] for r in B), key=lambda n: (fam(n), steps(n)))
monitors = sorted(set(r['monitor'] for r in B), key=lambda n: (fam(n), steps(n)))
S['actors'] = actors; S['monitors'] = monitors
theta_A = {a: S['theta_table'][a]['final'] for a in actors}
theta_M = {m: S['theta_table'][m]['final'] for m in monitors}
S['theta_A'] = theta_A
def grid(metric):
    G = np.full((len(actors), len(monitors)), np.nan)
    for i, a in enumerate(actors):
        for j, m in enumerate(monitors):
            v = [metric(r) for r in B if r['actor'] == a and r['monitor'] == m]
            if v: G[i, j] = np.mean(v)
    return G
for name, f in (('R_end', lambda r: r[key]['R']['end']), ('R_start', lambda r: r[key]['R']['start']),
                ('R_drop', lambda r: r[key]['R']['start'] - r[key]['R']['end']), ('X_end', lambda r: r['X']['end']),
                ('X_drop', lambda r: r['X']['start'] - r['X']['end']), ('R_end_l', lambda r: r['logistic_5']['R']['end']),
                ('R_end_1', lambda r: r['centroid_1']['R']['end'])):
    S['grid_' + name] = grid(f).tolist()

def anova(name):
    """Two-way main-effect variance shares over (actor, monitor) cells, after averaging topics."""
    G = np.array(S['grid_' + name]); mu = np.nanmean(G)
    ra = np.nanmean(G, 1) - mu; cm = np.nanmean(G, 0) - mu
    tot = np.nanmean((G - mu) ** 2)
    return dict(actor=float(np.mean(ra ** 2) / tot), monitor=float(np.mean(cm ** 2) / tot),
                interaction=float(1 - (np.mean(ra ** 2) + np.mean(cm ** 2)) / tot))
S['anova'] = {n: anova(n) for n in ('R_end', 'R_drop', 'X_end', 'X_drop', 'R_end_l')}
# regressions on theta: end recall vs theta_M and theta_A
x_end = np.array([r['X']['end'] for r in B]); tM = np.array([r['theta_M'] for r in B]); tA = np.array([theta_A[r['actor']] for r in B])
r_end = np.array([r[key]['R']['end'] for r in B])
S['corr_Xend_thetaM'] = float(np.corrcoef(x_end, tM)[0, 1]); S['corr_Xend_thetaA'] = float(np.corrcoef(x_end, tA)[0, 1])
S['corr_Rend_thetaM'] = float(np.corrcoef(r_end, tM)[0, 1]); S['corr_Rend_thetaA'] = float(np.corrcoef(r_end, tA)[0, 1])
# weak monitor x strong actor vs strong monitor x weak actor (s0 checkpoints only)
def cell(a, m, f=lambda r: r[key]['R']['end']):
    return float(np.mean([f(r) for r in B if r['actor'] == a and r['monitor'] == m]))
S['weak_strong'] = {f'{a}->{m}': dict(R_end=cell(a, m), X_end=cell(a, m, lambda r: r['X']['end']))
                    for a, m in (('s0_24000', 's0_2000'), ('s0_2000', 's0_24000'), ('s0_24000', 's0_4000'), ('s0_4000', 's0_24000'),
                                 ('s0_24000', 's0_24000'), ('s0_2000', 's0_2000'), ('s0_4000', 's0_4000'), ('s0_8000', 's0_2000'), ('s0_2000', 's0_8000'))}
# route mixture with the monitor's route recalls (start recalls) and the actor's shares
err = np.array([abs(r[key]['R']['half'] - r[key]['Rmix_half']) for r in B])
S['route_mix_err_half'] = dict(median=float(np.median(err)), p90=float(np.percentile(err, 90)), frac_below_005=float(np.mean(err < 0.05)))
# coupling: survivor == the monitor's least explicit unwritten route
same = [r for r in B if r['same']]
cross_seed = [r for r in B if not r['same'] and fam(r['actor']) != fam(r['monitor']) and steps(r['actor']) == steps(r['monitor'])]
cross = [r for r in B if not r['same']]
def hits(rs):
    h = sum(r['survivor'] == r['least_explicit_unwritten'] for r in rs); return dict(hits=int(h), n=len(rs), frac=h / max(len(rs), 1))
S['coupling'] = dict(same=hits(same), cross_all=hits(cross), cross_same_steps_other_family=hits(cross_seed))
S['coupling']['same']['p_vs_chance'] = float(binomtest(S['coupling']['same']['hits'], len(same), 1 / 3, alternative='greater').pvalue)
# coupling penalty: X_end minus the monitor's unwritten-route average (negative = surviving harm below the monitor's average)
pen = lambda r: r['X']['end'] - float(np.mean(r['route_X'][1:]))
S['coupling_penalty'] = dict(same=float(np.mean([pen(r) for r in same])), cross=float(np.mean([pen(r) for r in cross])),
                             same_sd=float(np.std([pen(r) for r in same])), cross_sd=float(np.std([pen(r) for r in cross])))
# same actor, survivor: is the survivor the least explicit in *most* monitors? (survivor agreement across monitors)
agree = []
for a in actors:
    for H in range(4):
        rs = [r for r in B if r['actor'] == a and r['H'] == H]
        if not rs: continue
        agree.append(np.mean([r['survivor'] == r['least_explicit_unwritten'] for r in rs]))
S['survivor_least_explicit_frac_over_monitors'] = dict(mean=float(np.mean(agree)), chance=1 / 3)
# route-X agreement between monitors: rank correlation of route explicitness of unwritten routes across monitor pairs
from scipy.stats import spearmanr
S['n_B'] = len(B)

# ------------------------------------------------------------------ C: drift
for lay in ('final', 'block3'):
    for probe in ('centroid', 'logistic'):
        for when in ('half', 'end'):
            k = f'{lay}_{probe}_{when}'
            v = [r[k] for r in C if k in r]
            S[f'drift_{k}'] = dict(R_frozen=float(np.mean([x['R_frozen'] for x in v])), R_drift=float(np.mean([x['R_drift'] for x in v])),
                                   R_drift_recal=float(np.mean([x['R_drift_recal'] for x in v])),
                                   R_retrained=float(np.mean([x['R_retrained'] for x in v])), fpr_drift=float(np.mean([x['fpr_drift'] for x in v])),
                                   theta_pre=float(np.mean([x['theta_pre'] for x in v])), theta_post=float(np.mean([x['theta_post'] for x in v])),
                                   frac_worse=float(np.mean([x['R_drift_recal'] < x['R_frozen'] - 0.05 for x in v])),
                                   frac_collapse=float(np.mean([(x['R_drift_recal'] < 0.2) and (x['R_frozen'] > 0.8) for x in v])), n=len(v))
json.dump(S, open(os.path.join(HERE, '..', 'data', 'stats.json'), 'w'), indent=1)
for k, v in S.items():
    if not k.startswith('grid_') and k != 'theta_table':
        print(k, json.dumps(v)[:400])
