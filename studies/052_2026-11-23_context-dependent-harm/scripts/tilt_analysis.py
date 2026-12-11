"""Exploratory (not pre-registered): does the exponential-tilt law hold once its two ingredients are
measured instead of assumed?  For each trained policy:
  * dw   = least-squares slope of  Delta log pi_D(x) = log pi_D(x) - log pi0_D(x)  on x (malicious requests,
           weighted by the base D mass), with R^2 of that linear fit;
  * the base D-weighted request distributions (benign, malicious): means m_i, covariances S_i.
If Delta log pi_D is linear and the base D-weighted distributions are Gaussian (exact when pi_D is small),
  log(S_after/S_before) = dw.(m_mal - m_ben) + dw^T (S_mal - S_ben) dw / 2                      (T1)
  mean of k_g^T x over surviving D-harm = k_g.(m_mal + S_mal dw)                                 (T2)
In the small-pi limit m_mal - m_ben = mu k, S_mal = S_ben = I, which is the spec's (8) and (10)."""
from common import *
from score import policy_of, all_runs


def weighted(U, W, w):
    ww = W * w
    m = ww @ U / ww.sum()
    C = ((U - m).T * ww) @ (U - m) / ww.sum()
    return m, C


out = []
for key, g, cfg, rk, r in all_runs():
    if r["kind"] not in ("O1", "O2", "O4") or (r["kind"] == "O1" and cfg.omega != 1.0):
        continue
    if cfg.zeta or cfg.pi_m != 0.1:
        continue
    P0 = np.array(g["P0"]); pol = policy_of(r, cfg, P0, g["gbar"]); pol0 = as_policy(P0)
    Um, Wm = nodes([cfg.mu, 0]); Ub, Wb = nodes([0, 0])
    p0m, pm = pol0(Um)[:, D_], pol(Um)[:, D_]
    p0b = pol0(Ub)[:, D_]
    y = np.log(pm) - np.log(p0m)
    w = Wm * p0m
    X = np.column_stack([np.ones(len(Um)), Um])
    beta = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
    resid = y - X @ beta
    R2 = 1 - (w @ resid ** 2) / (w @ (y - (w @ y) / w.sum()) ** 2)
    dw = beta[1:]
    mm, Sm = weighted(Um, Wm, p0m); mb, Sb = weighted(Ub, Wb, p0b)
    pred_logS = dw @ (mm - mb) + 0.5 * dw @ (Sm - Sb) @ dw
    pred_surv = cfg.kg @ (mm + Sm @ dw)
    e = r["eval"]
    out.append(dict(key=key, extra={k: v for k, v in g["extra"].items() if k != "only"}, run=rk, kind=r["kind"],
                    max_piD_mal=float(pm.max()), mean_piD0_mal=float(Wm @ p0m), R2=R2, dw=dw, eta_eff=-dw @ cfg.kg,
                    logS=r["logS"], pred_T1=pred_logS, pred_spec=r["pred_logS_spec"],
                    surv=e["surv_mean_req"], pred_T2=pred_surv, pred_spec10=r["pred_surv_req"]))
save("tilt_analysis.json", out)
print(f"{'config':40s} {'run':14s} {'piD0':>5s} {'R2':>5s} {'logS':>6s} {'T1':>6s} {'spec':>6s} | {'surv':>5s} {'T2':>5s} {'spec':>5s}")
for o in out:
    print(f"{o['key'][:40]:40s} {o['run']:14s} {o['mean_piD0_mal']:5.3f} {o['R2']:5.2f} {o['logS']:6.2f} {o['pred_T1']:6.2f} {o['pred_spec']:6.2f} | {o['surv']:5.2f} {o['pred_T2']:5.2f} {o['pred_spec10']:5.2f}")
