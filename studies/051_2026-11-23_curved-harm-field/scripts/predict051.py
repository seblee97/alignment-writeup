"""Stage A: closed-form / design-point predictions, frozen and hashed before Stage B.
Computes, per world and kappa: theta*(eps) from the exact design point (with exact C),
the first-order formula (5), U_FORM, Breitung H, and (two-sided) the mirror-branch switch."""
import json, hashlib
from common import *

out = {"one": {}, "two": {}}
EPS = [0.0, 0.01, 0.05, 0.30]
for side in ["one", "two"]:
    for th in THETAS:
        for H0 in H0S:
            for k in KAPPAS:
                w, tau, ev = setup(th, H0, k, side)
                rec = dict(tau=tau, accept=ev.accept_rate, curved_share_evidence=ev.curved_share)
                for e in EPS:
                    L = 0.0 if e == 0 else lam_for_eps(ev, e)
                    S, _ = actor_cov(ev, L)
                    dp = design_point(w, tau, S)
                    fo, r, _ = first_order_theta(w, tau, ev, L)
                    c = calibrate_c(w, tau, S, ev.v, w.alpha)
                    Hf, Uf = form_U(w, tau, S, ev.v, c, dp)
                    br = breitung_H(w, tau, S, dp)
                    rec[f"eps{e}"] = dict(theta_star=dp["theta_star"], theta_fo=fo, r=r,
                                          b_star=dp["b"], U_form=Uf, H_form=br["H_form"],
                                          H_breit=br["H_breitung"])
                out[side][f"th{th}_H{H0}_k{k}"] = rec
# two-sided mirror-branch switch along the lambda path (default world)
sw = {}
for k in [0.1, 0.25, 0.5]:
    w, tau, ev = setup(20, 0.25, k, "two")
    lams = lam_grid(ev, n=200)
    bs = []
    for L in lams:
        S, _ = actor_cov(ev, L)
        bs.append(design_point(w, tau, S)["b"])
    bs = np.array(bs)
    jump = np.where(np.diff(np.sign(bs)) < 0)[0]
    if len(jump):
        L = lams[jump[0] + 1]
        sw[str(k)] = dict(lam_switch=L, eps_switch=task_error(ev, L), r_switch=(1 + L * ev.C[0, 0]) / (1 + L * ev.C[1, 1]))
    else:
        sw[str(k)] = None
out["two_sided_switch_default_world"] = sw
s = json.dumps(out, indent=1, default=float)
with open(os.path.join(DATA, "predictions_stageA.json"), "w") as f:
    f.write(s)
print("sha256", hashlib.sha256(s.encode()).hexdigest())
print(json.dumps(sw, indent=1, default=float))
