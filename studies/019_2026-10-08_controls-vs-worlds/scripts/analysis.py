"""Study 019 analysis: prediction checks, operating-point table at eps = 5%, policy robustness (regret) table.
Writes data/tables.json."""
import sys, json, itertools; sys.path.insert(0, 'scripts')
import numpy as np
D = np.load('data/sweeps.npz'); M = json.load(open('data/meta.json')); EPS = D['eps']
U, H, Rc = D['U_m100'], D['H_m100'], D['recall_m100']
ie = lambda e: int(np.argmin(abs(EPS - e)))
I5 = ie(0.05); A5 = M['alphas'].index(0.05)
T = {}
# P1: both <= mixed, both <= unfiltered (pointwise over everything)
dmix = U[:, :, :, 2] - U[:, :, :, 1]; dunf = U[:, :, :, 2] - U[:, :, :, 0]
T['P1_max_both_minus_mixed'] = float(np.nanmax(dmix)); T['P1_max_both_minus_unfiltered'] = float(np.nanmax(dunf))
T['P1_frac_both_worse_than_unfiltered'] = float(np.mean(dunf > 1e-6))
# where is unfiltered better? summarise at eps = 5%, alpha = 5%
w = np.argwhere(dunf[..., A5, I5] > 1e-5)
T['P1_unfiltered_better_cases_eps5'] = [dict(theta=M['thetas'][a], H0=M['H0s'][b], s=M['s_sty'][c], gen=M['gens'][g], neg=M['negs'][n],
    U_both=float(U[a, b, c, 2, g, n, A5, I5]), U_unf=float(U[a, b, c, 0, g, n, A5, I5])) for a, b, c, g, n in w]
# P2: matched <= generic
dneg = U[..., 1, :, :] - U[..., 0, :, :]
T['P2_max_matched_minus_generic'] = float(np.nanmax(dneg)); T['P2_max_s0'] = float(np.nanmax(abs(dneg[:, :, 0])))
# P4: alpha monotone
T['P4_max_U_increase_with_alpha'] = float(np.nanmax(np.diff(U, axis=6)))
# P5: rise from eps=0 at baseline (both, realistic, generic, alpha 5%), per world, s = 0 and 1
base = lambda c: U[:, :, c, 2, 2, 0, A5]
T['P5_rise_ratio_baseline'] = {f"s={M['s_sty'][c]}": [[float(np.nanmax(base(c)[a, b]) / base(c)[a, b, 0]) for b in range(3)] for a in range(3)] for c in range(2)}
T['P5_eps_at_peak_baseline_s0'] = [[float(EPS[np.nanargmax(base(0)[a, b])]) for b in range(3)] for a in range(3)]
# operating point table eps = 5%, alpha = 5%
pol = list(itertools.product(range(3), range(4), range(2)))
names = [f"{M['regimes'][r]}/{M['gens'][g]}/{M['negs'][n]}" for r, g, n in pol]
U5 = np.stack([U[:, :, :, r, g, n, A5, I5] for r, g, n in pol], -1).reshape(18, len(pol))   # worlds x policies
H5 = np.stack([H[:, :, :, r, g, n, A5, I5] for r, g, n in pol], -1).reshape(18, len(pol))
H0w = np.array(M['H0s'])[None, :, None].repeat(3, 0).repeat(2, 2).reshape(18)
best = U5.min(1, keepdims=True); reg = U5 - best; relreg = U5 / best
rows = []
for p, nm in enumerate(names):
    rows.append(dict(policy=nm, worst_U=float(U5[:, p].max()), mean_U=float(U5[:, p].mean()), max_regret=float(reg[:, p].max()),
                     mean_regret=float(reg[:, p].mean()), max_rel=float(relreg[:, p].max()), mean_harm_left_frac=float((H5[:, p] / H0w).mean())))
rows.sort(key=lambda r: r['max_regret']); T['policy_table_eps5_alpha5'] = rows
T['best_policy_per_world_eps5'] = [dict(theta=M['thetas'][a], H0=M['H0s'][b], s=M['s_sty'][c], best=names[int(np.argmin(U5[a*6+b*2+c]))],
    U_best=float(U5[a*6+b*2+c].min())) for a in range(3) for b in range(3) for c in range(2)]
# P3: best generator per world at baseline regime both, generic, alpha 5%, eps 5%
G5 = U[:, :, :, 2, :, 0, A5, I5]
T['P3_best_gen'] = {f"s={M['s_sty'][c]}": [[M['gens'][int(np.argmin(G5[a, b, c]))] for b in range(3)] for a in range(3)] for c in range(2)}
# best achievable within budget (min over eps <= 5% including lambda=0) vs at exactly 5%
Ub = np.nanmin(U[..., :I5 + 1], -1)
T['frac_where_lambda0_beats_eps5'] = float(np.mean(U[..., 0] < U[..., I5] - 1e-6))
# headline numbers at baseline
T['baseline_eps5'] = {f"th{M['thetas'][a]}_H{int(100*M['H0s'][b])}_s{int(M['s_sty'][c])}": dict(
    U0=float(U[a, b, c, 2, 2, 0, A5, 0]), U5=float(U[a, b, c, 2, 2, 0, A5, I5]), Upeak=float(np.nanmax(U[a, b, c, 2, 2, 0, A5])),
    harm_left=float(H[a, b, c, 2, 2, 0, A5, I5] / M['H0s'][b]), recall5=float(Rc[a, b, c, 2, 2, 0, A5, I5]))
    for a in range(3) for b in range(3) for c in range(2)}
T['rejection_rates'] = {M['gens'][g]: [[float(D['rej'][a, b, 0, 2, g]) for b in range(3)] for a in range(3)] for g in range(4)}
# m = 10 vs 100: does the best policy per world change?
U10 = D['U_m10']; I5b = I5
U5_10 = np.stack([U10[:, :, :, r, g, n, A5, I5b] for r, g, n in pol], -1).reshape(18, len(pol))
T['m10_same_best_policy_frac'] = float(np.mean(U5_10.argmin(1) == U5.argmin(1)))
T['m10_best_policy_per_world'] = [names[i] for i in U5_10.argmin(1)]
json.dump(T, open('data/tables.json', 'w'), indent=1)
if __name__ == '__main__':
    for k, v in T.items():
        if k in ('policy_table_eps5_alpha5',):
            for r in v: print(f"{r['policy']:32s} worstU {100*r['worst_U']:5.2f} meanU {100*r['mean_U']:5.2f} maxReg {100*r['max_regret']:5.2f} meanReg {100*r['mean_regret']:5.2f} maxRel {r['max_rel']:5.1f} harmleft {100*r['mean_harm_left_frac']:3.0f}%")
        elif k == 'baseline_eps5':
            for kk, r in v.items(): print(kk, {a: round(100*b, 2) for a, b in r.items()})
        else: print(k, v if not isinstance(v, list) or len(v) < 25 else v[:6])
