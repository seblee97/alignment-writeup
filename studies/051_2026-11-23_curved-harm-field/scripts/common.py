import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
STUDY = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(STUDY, "data")
FIG = os.path.join(STUDY, "figures")
import numpy as np
from actmon_ext.curved import *  # noqa

THETAS = [10.0, 20.0, 35.0]
H0S = [0.10, 0.25, 0.40]
KAPPAS = [-0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5]


def setup(theta=20.0, H0=0.25, kappa=0.0, side="one", **kw):
    w = World(theta_deg=theta, H0=H0, kappa=kappa, side=side, **kw)
    tau = calibrate_tau(w)
    ev = evidence(w, tau)
    return w, tau, ev


def first_order_theta(w, tau, ev, lam):
    """Spec eq. (5) with the prototypical selectivity r = (1+lam C_pp)/(1+lam C_qq)."""
    th = w.th
    r = (1 + lam * ev.C[0, 0]) / (1 + lam * ev.C[1, 1])
    bstar = tau * np.sin(th) * np.cos(th) * (r ** 2 - 1) / (r ** 2 * np.sin(th) ** 2 + np.cos(th) ** 2)
    return w.theta_deg + np.degrees(np.arctan(w.kappa * bstar)), r, bstar


def sweep(w, tau, ev, lams=None, form=True):
    lams = lam_grid(ev) if lams is None else lams
    rows = []
    for L in lams:
        o = outcome(w, ev, L)
        dp = design_point(w, tau, o.Sigma)
        fo, r, bst = first_order_theta(w, tau, ev, L)
        row = dict(lam=L, eps=o.eps, H=o.H, U=o.U, recall=o.recall, c=o.c,
                   theta_star=dp["theta_star"], b_star=dp["b"], theta_fo=fo, r=r)
        if form:
            Hf, Uf = form_U(w, tau, o.Sigma, ev.v, o.c, dp)
            br = breitung_H(w, tau, o.Sigma, dp)
            row.update(U_form=Uf, H_formplane=Hf, H_form=br["H_form"], H_breit=br["H_breitung"], k_w=br["k_w"])
        rows.append(row)
    return rows


def at_eps(w, ev, eps):
    L = lam_for_eps(ev, eps, w.m)
    return outcome(w, ev, L)
