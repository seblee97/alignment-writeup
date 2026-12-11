"""Curvature amplification index per world: A = [U5(+k) - U5(-k)] / [U0(+k) - U0(-k)], k = 0.25 (one-sided),
against the design-point distance beta at eps = 5% (kappa = 0). A > 1: training amplifies the curvature effect
(rotation channel); A < 1: training erases it (flattening channel)."""
import json
from common import *
sw = json.load(open(os.path.join(DATA, "sweep.json")))
out = {}
for th in THETAS:
    for H0 in H0S:
        g = lambda k: sw[f"one|{th}|{H0}|{k}"]
        U0p, U0m = g(0.25)["U0"], g(-0.25)["U0"]
        U5p, U5m = g(0.25)["eps5"]["U"], g(-0.25)["eps5"]["U"]
        w, tau, ev = setup(th, H0, 0.0)
        S, _ = actor_cov(ev, lam_for_eps(ev, .05))
        beta = design_point(w, tau, S)["beta"]
        out[f"{th}|{H0}"] = dict(theta=th, H0=H0, beta5=beta, A=(U5p - U5m) / (U0p - U0m), dU0=U0p - U0m, dU5=U5p - U5m)
        print(th, H0, "beta5 %.2f  dU0 %.4f  dU5 %.4f  A %.2f" % (beta, U0p - U0m, U5p - U5m, out[f'{th}|{H0}']['A']))
json.dump(out, open(os.path.join(DATA, "amplification.json"), "w"), indent=1, default=float)
