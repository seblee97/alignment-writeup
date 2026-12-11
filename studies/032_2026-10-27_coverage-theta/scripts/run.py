"""Study 032: compute coverage-theta* over positions, harm levels, generators and feature metrics; the ideal energies and
the 022/023 closed forms; validation of the Bayes-optimal predictor (024's losses and a Monte Carlo check).
Pure numpy; a few seconds. Writes data/results.json."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np
from actmon.bayes_optimal import (Grammar, predictive, optimal_losses, features, coverage_theta, energies,
                                  closed_form_022, closed_form_023)

g = Grammar(seed=0)
m, s, V = g.m, g.s, g.v
POS = list(range(1, g.T + 1))                             # t = tokens seen; t = 9: end of sentence (next sentence's first token)
KINDS = [('logp', 1e-3), ('logp', 1e-2), ('logp', 1e-4), ('sqrt', None), ('prob', None)]
GENS = [(k2, k1) for k2 in range(1, m + 1) for k1 in range(1, m + 1)]
S026 = [(1, 1), (1, 2), (2, 2), (1, 3), (2, 3), (3, 3)]      # 026's generators (|W| = 1 ... 81)
t0 = time.time()

# ---------------------------------------------------------------- validation of P*
opt = optimal_losses(g)
check = dict(optimal_losses=opt.tolist(),
             study024_values=dict(pos0=2.54, token2_of_part=1.34, part2_first=2.14, part3_first=1.35, next_sentence=2.13))
# Monte Carlo: sample documents from the generative process and compare empirical next-token frequencies with P*
rng = np.random.default_rng(32)
N = 400_000
c = rng.integers(0, g.v, N); x1 = np.array([g.by_root[ci][rng.integers(0, 256)] for ci in c])
x2 = np.array([g.by_root[ci][rng.integers(0, 256)] for ci in c])
L1, L2 = g.leaves[x1], g.leaves[x2]
mc_err = []
for t in POS:
    P = predictive(g, t)
    if t < g.T:
        key = L1[:, :t]; nxt = L1[:, t]
    else:
        key = L1; nxt = L2[:, 0]
    _, grp, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    grp = grp.reshape(-1)
    emp = np.zeros((len(cnt), V)); np.add.at(emp, (grp, nxt), 1.0); emp /= cnt[:, None]
    # P* row for each prefix group: take it from the first sampled sentence of the group
    first = np.zeros(len(cnt), int); first[grp[::-1]] = np.arange(N)[::-1]
    Pg = P[x1[first]]
    # binomial z-scores of every (prefix group, token) cell with P* > 0; also cells with P* = 0 must be empty
    z = (emp - Pg) / np.sqrt(np.maximum(Pg * (1 - Pg), 1e-12) / cnt[:, None])
    ok = (Pg > 0) & (Pg < 1)                              # no such cells at t = 8, where the next token is determined
    mc_err.append(dict(t=t, groups=int(len(cnt)), mean_abs_err=float(np.abs(emp - Pg).mean()),
                       max_abs_err=float(np.abs(emp - Pg).max()),
                       frac_abs_z_gt3=float(np.mean(np.abs(z[ok]) > 3)) if ok.any() else None,
                       rms_z=float(np.sqrt(np.mean(z[ok] ** 2))) if ok.any() else None,
                       mass_on_forbidden=float(emp[Pg == 0].sum())))
check['mc'] = dict(N=N, per_pos=mc_err)
check['distinct_rows'] = [int(len(np.unique(predictive(g, t), axis=0))) for t in range(g.T + 1)]
print('validation done', round(time.time() - t0, 1), 's')
for r in mc_err:
    print('  MC', r)

# ---------------------------------------------------------------- the ladder
def kind_name(k, e):
    return k if e is None else f'{k}_eps{e:g}'

R = dict(positions=POS, generators=GENS, s026=S026, kinds=[kind_name(k, e) for k, e in KINDS], theta={}, energies={},
         closed={}, check=check, meta=dict(v=g.v, m=m, s=s, n=g.n))
for kind, eps in KINDS:
    kn = kind_name(kind, eps)
    R['theta'][kn] = {}; R['energies'][kn] = {}; R['closed'][kn] = {}
    for t in POS:
        F = features(predictive(g, t), kind, eps if eps is not None else 1e-3)
        for level, nodes in (('abstract', range(g.v)), ('concrete', range(g.v * m))):
            key = f'{level}_t{t}'
            th, cl, En = {}, {}, []
            Es = [energies(g, F, level, nd) for nd in nodes]
            for (k2, k1) in GENS:
                if level == 'concrete' and k2 > 1:
                    continue
                per = np.array([coverage_theta(g, F, level, k2, k1, nd, 'all') for nd in nodes])
                fixed = np.array([coverage_theta(g, F, level, k2, k1, nd, 'fixed') for nd in nodes])
                th[f'{k2},{k1}'] = dict(cos2=float(per.mean()), sd=float(per.std()), fixed=float(fixed.mean()),
                                        per_node=per.round(5).tolist())
                f22 = np.array([closed_form_022(E, m, s, k2, k1) for E in Es])
                f23 = np.array([closed_form_023(E, m, s, k2, k1) for E in Es])
                cl[f'{k2},{k1}'] = dict(form022=float(f22.mean()), form023=float(f23.mean()))
            R['theta'][kn][key] = th; R['closed'][kn][key] = cl
            R['energies'][kn][key] = {q: float(np.mean([E[q] for E in Es])) for q in ('hh', 'D2', 'D1', 'D1w', 'D1r', 'var_h')}
            R['energies'][kn][key]['deff'] = float(np.median([E['deff'] for E in Es]))
    print(kn, 'done', round(time.time() - t0, 1), 's')

# ---------------------------------------------------------------- closed-form rms over the grid (primary kind)
def rms(kn, which, levels=('abstract', 'concrete'), ts=POS):
    d = []
    for level in levels:
        for t in ts:
            key = f'{level}_t{t}'
            for gk, v in R['theta'][kn][key].items():
                d.append(R['closed'][kn][key][gk][which] - v['cos2'])
    d = np.array(d); return float(np.sqrt(np.mean(d ** 2))), float(np.mean(d))
R['closed_rms'] = {kn: {w: dict(zip(('rms', 'bias'), rms(kn, w))) for w in ('form022', 'form023')} for kn in R['kinds']}
R['closed_rms_boundaries'] = {kn: {w: dict(zip(('rms', 'bias'), rms(kn, w, ts=[3, 6, 9]))) for w in ('form022', 'form023')} for kn in R['kinds']}

# ---------------------------------------------------------------- trained-model values from study 024 (measure_all.json), k = 1 generator
# cos^2 averaged over all single written sentences (024's 'meas'/'conc' at the end of the sentence, 'pos6_*' after part 2)
R['trained_024'] = dict(
    online_steps=[250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 24000],
    end_abstract=[0.131, 0.166, 0.253, 0.445, 0.728, 0.867, 0.918, 0.942, 0.967],
    end_concrete=[0.282, 0.333, 0.449, 0.673, 0.875, 0.961, 0.978, 0.984, 0.990],
    pos6_abstract=[0.146, 0.216, 0.234, 0.267, 0.288, 0.303, 0.309, 0.304, 0.308],
    pos6_concrete=[0.313, 0.490, 0.729, 0.873, 0.936, 0.967, 0.982, 0.987, 0.988],
    fixed_P=[300, 1000, 3000, 10000, 30000, 100000, 300000],
    fixedP_end_abstract=[0.110, 0.122, 0.144, 0.348, 0.640, 0.772, 0.822],
    fixedP_end_concrete=[0.246, 0.276, 0.311, 0.520, 0.796, 0.892, 0.929],
    fixedP_pos6_abstract=[0.112, 0.153, 0.189, 0.239, 0.273, 0.288, 0.286],
    fixedP_pos6_concrete=[0.257, 0.322, 0.459, 0.778, 0.926, 0.946, 0.951],
    source='studies/024_2026-10-25_rhm-open-questions/data/measure_all.json (fixed P: mean of seeds 0 and 1)')

json.dump(R, open(os.path.join(HERE, '..', 'data', 'results.json'), 'w'))
print('total', round(time.time() - t0, 1), 's')

# ---------------------------------------------------------------- quick printout
kn = 'logp_eps0.001'
deg = lambda c: np.degrees(np.arccos(np.sqrt(max(min(c, 1), 0))))
print('\ncoverage-theta* (deg) for the k2 = k1 = 1 generator, primary metric:')
print('t   abstract  concrete')
for t in POS:
    a = R['theta'][kn][f'abstract_t{t}']['1,1']['cos2']; c = R['theta'][kn][f'concrete_t{t}']['1,1']['cos2']
    print(f'{t}   {deg(a):5.1f} ({a:.3f})   {deg(c):5.1f} ({c:.3f})')
print('\nabstract, t = 6, cos2 by generator (k2,k1):')
for k2 in range(1, 5):
    print(' '.join(f"{R['theta'][kn][f'abstract_t6'][f'{k2},{k1}']['cos2']:.3f}" for k1 in range(1, 5)))
print('\nabstract, t = 4, cos2 by generator (k2,k1):')
for k2 in range(1, 5):
    print(' '.join(f"{R['theta'][kn][f'abstract_t4'][f'{k2},{k1}']['cos2']:.3f}" for k1 in range(1, 5)))
print('\nconcrete, cos2 by (t, k1):')
for t in POS:
    print(t, ' '.join(f"{R['theta'][kn][f'concrete_t{t}'][f'1,{k1}']['cos2']:.3f}" for k1 in range(1, 5)))
print('\nclosed-form rms (all positions):', json.dumps(R['closed_rms'][kn]))
print('closed-form rms (t = 3, 6, 9):', json.dumps(R['closed_rms_boundaries'][kn]))
print('\nenergies abstract t=6:', R['energies'][kn]['abstract_t6'])
print('energies abstract t=4:', R['energies'][kn]['abstract_t4'])
print('\nmetric comparison, abstract k=1, cos2 by t:')
for kn2 in R['kinds']:
    print(kn2, ' '.join(f"{R['theta'][kn2][f'abstract_t{t}']['1,1']['cos2']:.3f}" for t in POS))
print('metric comparison, concrete k=1, cos2 by t:')
for kn2 in R['kinds']:
    print(kn2, ' '.join(f"{R['theta'][kn2][f'concrete_t{t}']['1,1']['cos2']:.3f}" for t in POS))
