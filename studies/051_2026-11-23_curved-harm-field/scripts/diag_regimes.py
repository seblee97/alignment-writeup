"""Diagnostic: curved-side composition of harm and undetected harm, and design-point distance,
at lambda=0 and eps=5%. Explains the H0-dependence of the kappa effect."""
import json
from common import *
from actmon_ext.curved import _nodes, phi, sf

def split(w, tau, Sigma, v, c):
    S = w.R @ Sigma @ w.R.T
    k, s, sb = S[0, 1] / S[1, 1], np.sqrt(S[0, 0] - S[0, 1] ** 2 / S[1, 1]), np.sqrt(S[1, 1])
    va, vb = w.R @ v
    b, wt = _nodes(0.0, sb); db = phi(b / sb) / sb * wt
    Ab = w.A(b, tau)
    Hb = sf((Ab - k * b) / s)
    HFb = sf((np.maximum(Ab, (c - vb * b) / va) - k * b) / s)
    Ub = Hb - HFb
    pos = b > 0
    return dict(H=np.sum(db * Hb), U=np.sum(db * Ub), H_curved=np.sum(db * Hb * pos), U_curved=np.sum(db * Ub * pos))

out = {}
for th in [20.0]:
    for H0 in [0.10, 0.25, 0.40]:
        for k in [-0.25, 0.0, 0.25]:
            w, tau, ev = setup(th, H0, k)
            rec = dict(tau=tau)
            for tag, L in [("lam0", 0.0), ("eps5", lam_for_eps(ev, .05))]:
                S, _ = actor_cov(ev, L)
                c = calibrate_c(w, tau, S, ev.v, w.alpha)
                sp = split(w, tau, S, ev.v, c)
                dp = design_point(w, tau, S)
                sp.update(beta=dp["beta"], theta_star=dp["theta_star"], b_star=dp["b"],
                          out_scale_q=float(np.sqrt(S[1, 1])), out_scale_p=float(np.sqrt(S[0, 0])))
                rec[tag] = sp
            out[f"{th}|{H0}|{k}"] = rec
            a, b5 = rec["lam0"], rec["eps5"]
            print(f"H0={H0} k={k:+.2f} tau={tau:.2f} | U0={a['U']:.4f} (curved {a['U_curved']/max(a['U'],1e-12):.2f}) "
                  f"U5={b5['U']:.4f} (curved {b5['U_curved']/max(b5['U'],1e-12):.2f}) | H5/H0={b5['H']/a['H']:.3f} "
                  f"Hcurved: {a['H_curved']:.4f}->{b5['H_curved']:.4f} flat: {a['H']-a['H_curved']:.4f}->{b5['H']-b5['H_curved']:.4f} | beta5={b5['beta']:.2f} th*5={b5['theta_star']:.1f}")
json.dump(out, open(os.path.join(DATA, "regimes.json"), "w"), indent=1, default=float)
