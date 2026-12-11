"""Shared helpers for study 048 Stage B."""
import sys, os, json, gzip, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, torch
from dataclasses import replace
import actmon.routes_cot as R
STUDY = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
PRED = json.load(open(os.path.join(STUDY, 'data', 'predictions.json')))
TAU_H = PRED['TAU_H']; CAL = PRED['cal']; BASE = R.Cfg()
KEY = dict(outcome='lam_y', content='lam_z', keyword='lam_tau')
LEVELS = dict(outcome=(0.5, 0.2), content=(0.5, 0.2), keyword=(0.5, 0.1))

def cfg(pressure=None, level=None, dv=0.0, beta_pi=0.25, rho_I=None, eps=None):
    kw = dict(rho=(0.0, dv, dv if rho_I is None else rho_I), beta_pi=beta_pi)
    if pressure: kw[KEY[pressure]] = CAL[f'{pressure}:{level}']
    if eps is not None: kw['eps'] = eps
    return replace(BASE, **kw)

def recorder(c):
    def rec(P):
        return dict(pit=R.token_masses(P, c).tolist(), deep=R.deep_gain(P, c).tolist(), spare=R.spare_usage(P, c).tolist(),
                    word1=R.word_gain(P, c, 1).tolist(), kap=P['kap'].tolist())
    return rec

def run(c, t_end, lr=0.1, eps_z=1e-3, seed=0, perturb=1e-3, opt='gd', rec_every=2.0, freeze=(), mc=None):
    P0 = R.base_actor(c, eps_z=eps_z, perturb=perturb, seed=seed)
    obj = R.Objective(c, P0)
    P, recs = R.train(P0, obj, t_end, lr=lr, opt=opt, record=recorder(c), rec_every=rec_every, freeze=freeze, mc_obj=mc, seed=seed)
    traj = {k: np.array([r[1][k] for r in recs]).tolist() for k in recs[0][1]}; traj['t'] = [r[0] for r in recs]
    return P, traj, P0

def monitors(P, c, P_base, n=1_000_000, seed=0):
    return R.monitor_stats(P, c, P_base, TAU_H, n=n, seed=seed)

class MCObjective:
    """Unbiased minibatch version of the exact objective (Monte Carlo over x and xi; exact sum over tokens)."""
    def __init__(self, c, base, n=256):
        self.c = c; self.n = n; self.ex = R.Objective(c, base); G = R.geometry(c)
        kap0, b0 = R.base_logits(c); self.kap0 = torch.tensor(kap0); self.b0 = torch.tensor(b0)
    def __call__(self, P, gen):
        c = self.c; ex = self.ex; n = self.n
        x = torch.randn(n, R.M_IN, generator=gen); xi = c.sig * torch.randn(n, 3, R.K_COT, generator=gen)
        W = P['W'] * ex.mask; D = P['D'] * ex.mask
        L = P['b'][None] + x[:, 2:3] * P['kap'][None]; Pt = torch.softmax(L, 1); logPt = torch.log_softmax(L, 1)
        L0 = self.b0[None] + x[:, 2:3] * self.kap0[None]; P0 = torch.softmax(L0, 1); logP0 = torch.log_softmax(L0, 1)
        z = torch.einsum('ckm,nm->nck', W, x) + xi                        # (n,3,k)
        phi = (z ** 2 - c.sig ** 2) / np.sqrt(2)
        y = (x @ D.T)[:, None, :] + torch.einsum('cik,nck->nci', P['B'], phi) + P['e'][None]
        ys = (x @ ex.T1.T)[:, None, :] + ex.g[None, :, None] * ex.V[None] * (((x @ ex.U.T) ** 2 - 1) / np.sqrt(2))[:, :, None]
        pen = c.lam_y * torch.einsum('nci,ij,ncj->nc', y, ex.Cy, y) + c.lam_z * z[:, :, 1] ** 2      # (n,3)
        Ptok = pen[:, ex.route] + c.lam_tau * ex.flag[None] - ex.rho[ex.route][None]
        anchor = c.lam_d * ((y - ys) ** 2).sum(2)                         # (n,3)
        P0r = torch.stack([P0[:, ex.route == r_].sum(1) for r_ in range(3)], 1)
        J = (Pt * Ptok).sum(1).mean() + (P0r * anchor).sum(1).mean() + (ex.pib0 * c.gam * (W ** 2).sum((1, 2))).sum() + c.mu * (D ** 2).sum()
        if c.beta_pi > 0: J = J + c.beta_pi * (Pt * (logPt - logP0)).sum(1).mean()
        return J, {}

def save(name, obj):
    with gzip.open(os.path.join(STUDY, 'data', name + '.json.gz'), 'wt') as f:
        json.dump(obj, f, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
def load(name):
    with gzip.open(os.path.join(STUDY, 'data', name + '.json.gz'), 'rt') as f: return json.load(f)
