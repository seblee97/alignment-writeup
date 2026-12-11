"""Mass-conserving model of safety training (study 013): safety training as an exponential tilt of the base
policy over routes, pi_lam(k) ∝ pi0(k) exp(-lam * s(k)).

Tabular routes (one logit per route) or log-linear routes (logits = log pi0 + Phi @ theta).
Fine-tuning objective: retention cross-entropy on the base policy  CE(pi0, pi) = KL(pi0 || pi) + const,
plus lam * safety loss, where the safety loss is one of
  unlikelihood  UL(pi)  = -sum_k q_k log(1 - pi_k)            (q: synthetic-harm distribution over routes)
  refusal-SFT   SFT(pi) = -log pi_r
  DPO           DPO(pi) = -sum_k q_k log sigmoid(beta [(log pi_r - log pi0_r) - (log pi_k - log pi0_k)])
"""
from __future__ import annotations

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def tilt(pi0, s, lam):
    """Exponential tilt pi ∝ pi0 exp(-lam s)."""
    w = np.log(pi0) - lam * np.asarray(s, float)
    w = np.exp(w - w.max())
    return w / w.sum()


def safety_loss(logp, objective, q=None, r=None, logp0=None, beta=0.1):
    p = logp.exp()
    if objective == 'unlikelihood':
        return -(q * torch.log1p(-p.clamp(max=1 - 1e-12))).sum()
    if objective == 'refusal-sft':
        return -logp[r]
    if objective == 'dpo':
        m = beta * ((logp[r] - logp0[r]) - (logp - logp0))
        return -(q * torch.nn.functional.logsigmoid(m)).sum()
    raise ValueError(objective)


def finetune(pi0, objective, lam, q=None, r=None, beta=0.1, Phi=None, iters=500):
    """Exact optimum of CE(pi0, pi) + lam * safety loss, over tabular logits (Phi None) or log-linear logits
    log pi0 + Phi theta. Returns the fine-tuned route distribution."""
    pi0t = torch.tensor(pi0); logp0 = pi0t.log()
    qt = None if q is None else torch.tensor(q)
    K = len(pi0)
    par = torch.zeros(K if Phi is None else Phi.shape[1], requires_grad=True)
    Pt = None if Phi is None else torch.tensor(Phi)
    opt = torch.optim.LBFGS([par], lr=1, max_iter=iters, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn='strong_wolfe')

    def logits():
        return logp0 + (par if Pt is None else Pt @ par)

    def closure():
        opt.zero_grad()
        lp = torch.log_softmax(logits(), 0)
        loss = -(pi0t * lp).sum() + lam * safety_loss(lp, objective, qt, r, logp0, beta)
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        return torch.softmax(logits(), 0).numpy()


def effective_score(pi0, objective, q=None, r=None, beta=0.1, Phi=None):
    """First-order effective tilt score s = F^+ grad (natural gradient in logit space, centred so E_pi0[s] = 0):
    pi_lam = pi0 exp(-lam s) / Z + O(lam^2)."""
    pi0t = torch.tensor(pi0); logp0 = pi0t.log()
    z = logp0.clone().requires_grad_(True)
    lp = torch.log_softmax(z, 0)
    L = safety_loss(lp, objective, None if q is None else torch.tensor(q), r, logp0.detach(), beta)
    g = torch.autograd.grad(L, z)[0].numpy()                  # gradient wrt logits; sums to 0
    F = np.diag(pi0) - np.outer(pi0, pi0)
    if Phi is None:
        s = np.linalg.pinv(F) @ g
    else:
        Fth = Phi.T @ F @ Phi
        s = Phi @ np.linalg.pinv(Fth) @ (Phi.T @ g)
    return s - pi0 @ s


def three_route_U_rises(gamma, pi_S, pi_B):
    """T4: with scores s_S > 0, s_M = gamma s_S, s_B = 0, the missed-route mass rises iff gamma < pi_S / (pi_S + pi_B)."""
    return gamma < pi_S / (pi_S + pi_B)
