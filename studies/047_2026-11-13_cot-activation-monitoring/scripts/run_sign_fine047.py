"""Amendment A1 (post hoc, after seeing the pre-registered sign-descent arm): sign descent at fine time resolution.
Escape time = first time the p_z-routed part of content p falls below half its base value (p content has left p_z),
which counts content moving to any other CoT direction, not only the spare subspace."""
from run_dyn047 import *
res = {}
for eta in [1e-3, 1e-4]:
    for lvl in [0.5, 0.2]:
        c = replace(BASE, lz=LZ[lvl])
        for eps in EPS:
            r = run(c, eps, 1.5, opt='sign', lr=eta, record=max(eta, 0.002), endmon=False)
            tr = r['traj']; pz0 = tr['pz_p'][0]
            r['t_leave'] = first_cross(tr['t'], -tr['pz_p'], -0.5 * pz0)
            r['H_min'] = tr['H'].min(axis=0)
            res[f'sign:{eta:g}:{lvl}:{eps:g}'] = r
            print(f"eta={eta:g} lvl={lvl} eps={eps:g}: t_leave={np.round(r['t_leave'],3)} H_min={np.round(r['H_min'],3)} H_end={np.round(tr['H'][-1],3)}", flush=True)
save('dyn_sign_fine047.json', res)
