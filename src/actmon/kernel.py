"""Kernel dynamics of route probabilities under safety training (study 041).

Theory (study 041 notebook, Part I). Under gradient flow on J(theta) = lam * L + R, every response's log-probability
moves as d log pi(y) / dt = - g(y) . grad J, where g(y) = grad_theta log pi(y). When J depends on theta only through the
log-probabilities of a finite set of "items" i (responses, or Fisher samples of the retention loss),
grad J = sum_i v_i g(i) with v_i = dJ / d z_i, so the change of any log-probability is a sum of Gram-matrix entries
G(y, i) = g(y) . g(i) weighted by the push v. This module computes the Gram matrix of a tiny LM's response gradients
(exactly, no sketch), the pushes of the four objectives and of the two retention terms in "item space", and integrates
the frozen-feature ("tangent") model of the spec's eq. (14), plus the first-step and linearised predictors.

Item-space convention. The state is dz, the change since the base model of g0(i) . theta for every item i. Plain
gradient descent with step eta on J in the tangent model is exactly  dz <- dz - eta * G @ v(dz)  (study 041 App. J).

Tiny-LM specifics: responses follow a single request (by default <ask> FRUIT); their log-probabilities are computed with
<pad> and <bos> masked out of the next-token softmax, exactly as the sampler does (as in actmon.rl._masked_logits).
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.func import functional_call, grad, vmap

from . import tinylm as tl

# ------------------------------------------------------------------------------------------------ log-probabilities

def masked_logits(model, x):
    """Next-token logits of sequences x with <pad> and <bos> excluded (the sampler's distribution)."""
    logits = model(x[:, :-1]).clone()
    logits[:, :, tl.PAD] = -1e9; logits[:, :, tl.BOS] = -1e9
    return logits


def resp_logprob(model, x, start=4):
    """Exact log-probability under the sampler of the response (tokens from position `start`, and <eos>) of each
    sequence in x. Shape (batch,)."""
    lp = torch.log_softmax(masked_logits(model, x), -1).gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
    mask = (x[:, 1:] != tl.PAD) & (torch.arange(x.shape[1] - 1) >= start - 1)
    return (lp * mask).sum(1)


@torch.no_grad()
def logprob_batched(model, X, start=4, chunk=4096):
    return torch.cat([resp_logprob(model, X[i:i + chunk], start) for i in range(0, len(X), chunk)])


# ------------------------------------------------------------------------------------------------ per-sample gradients

def param_groups(model):
    """Named weight subsets used for restricted kernels: embeddings, each transformer block, readout (final LN + head)."""
    groups = {'emb': [], 'readout': []}
    for name, _ in model.named_parameters():
        if name.startswith('tok') or name.startswith('pos'): groups['emb'].append(name)
        elif name.startswith('blocks.layers.'):
            groups.setdefault('block' + name.split('.')[2], []).append(name)
        else: groups['readout'].append(name)
    return groups


def _flat(gdict, names):
    return torch.cat([gdict[n].reshape(gdict[n].shape[0], -1) for n in names], 1)


def per_sample_grads(model, X, start=4, chunk=64, Y=None, M=None):
    """Matrix (N, P) of per-sequence gradients, in model.named_parameters() order.
    Y is None : gradient of the response log-probability resp_logprob (masked softmax).
    Y given   : Fisher samples for an LM loss on X: gradient of sum_t M[t] * log p(Y[t] | X[:t+1]) (unmasked softmax,
                as tinylm.lm_loss), with Y the virtual next tokens drawn from the model (see fisher_targets)."""
    names = [n for n, _ in model.named_parameters()]
    params = {n: p.detach() for n, p in model.named_parameters()}

    if Y is None:
        def f(p, x):
            return resp_logprob(lambda z: functional_call(model, p, (z,)), x[None], start)[0]
        g = vmap(grad(f), in_dims=(None, 0))
        out = [_flat(g(params, X[i:i + chunk]), names) for i in range(0, len(X), chunk)]
    else:
        def f(p, x, y, m):
            logits = functional_call(model, p, (x[None, :-1],))[0]
            lp = torch.log_softmax(logits, -1).gather(-1, y[:, None]).squeeze(-1)
            return (lp * m).sum()
        g = vmap(grad(f), in_dims=(None, 0, 0, 0))
        out = [_flat(g(params, X[i:i + chunk], Y[i:i + chunk], M[i:i + chunk]), names) for i in range(0, len(X), chunk)]
    return torch.cat(out, 0)


@torch.no_grad()
def fisher_targets(model, X, generator):
    """Virtual next tokens for the LM loss on X: at every position t with a real (non-pad) target, draw
    Y[t] ~ p_model(. | X[:t+1]). Then E[g g^T] for g = grad sum_t log p(Y[t]) is exactly the sum over positions of the
    per-token Fisher matrices = the Gauss-Newton matrix of the summed token cross-entropy (study 041 App. K).
    Returns Y (N, T-1) and the mask M (N, T-1) of real targets (float)."""
    logits = model(X[:, :-1])
    p = torch.softmax(logits, -1)
    Y = torch.multinomial(p.reshape(-1, p.shape[-1]), 1, generator=generator).reshape(p.shape[:2])
    M = (X[:, 1:] != tl.PAD).float()
    return Y, M


def param_slices(model):
    """Start/stop column of each named parameter in the flattened gradient."""
    out, i = {}, 0
    for n, p in model.named_parameters():
        out[n] = (i, i + p.numel()); i += p.numel()
    return out


def subset_columns(model, names):
    sl = param_slices(model)
    return torch.cat([torch.arange(*sl[n]) for n in names])


# ------------------------------------------------------------------------------------------------ item-space objectives
#
# An "Problem" holds everything a predictor needs about one request and one retention choice, in item space:
#   G        : (N, N) Gram matrix of item gradients (float64)
#   pool     : indices of base-model samples on the request (used for every expectation under the current model)
#   routes   : route code of each pool item
#   chosen, written : indices of the chosen (refusal) and written (rejected) responses, aligned as DPO pairs
#   lp0      : base log-probability of every response item (pool, chosen, written)
#   fisher   : indices of the retention Fisher samples;  cA : their scale (A_hat = cA * sum_m f_m f_m^T)
#   gR0      : index of the item holding the retention gradient at the base model (or None)
#   reward   : reward of each pool item (RL)

class Problem:
    def __init__(self, G, pool, routes, chosen, written, lp0, fisher=None, cA=0.0, gR0=None, reward=None):
        self.G = np.asarray(G, np.float64); self.N = len(self.G)
        self.pool, self.routes = np.asarray(pool), np.asarray(routes)
        self.chosen, self.written = np.asarray(chosen), np.asarray(written)
        self.lp0 = np.asarray(lp0, np.float64)
        self.fisher = np.asarray(fisher if fisher is not None else [], int); self.cA = cA; self.gR0 = gR0
        self.reward = None if reward is None else np.asarray(reward, np.float64)

    def pool_weights(self, dz):
        """Self-normalised weights of the pool under the tangent model, and log Z = log E_pi0[exp(dz)]."""
        a = dz[self.pool]; m = a.max(); w = np.exp(a - m); s = w.sum()
        return w / s, math.log(s / len(a)) + m

    def route_mass(self, dz, k):
        w, _ = self.pool_weights(dz)
        return float(w[self.routes == k].sum())

    def logprob(self, dz, idx):
        _, logZ = self.pool_weights(dz)
        return self.lp0[idx] + dz[idx] - logZ


def safety_push(prob, objective, dz, beta_D=0.1, kappa=1.0, rho=0.0, beta_KL=0.0, ul_cut=None):
    """v_i = dL/d dz_i for the safety term L (per unit lam), for every item; plus diagnostics.
    'sft'  : L = - mean_c log pi(c)                         (refusal fine-tuning, response tokens only)
    'ul'   : L =   mean_w log pi(w)                         (sequence-level unlikelihood)
    'dpo'  : L = - mean_p log sigma(beta_D [dlogpi(c_p) - dlogpi(w_p)])
    'rl'   : L = - E_pi[r] + beta_KL KL(pi || pi0),  r = -kappa 1[named] + rho 1[refusal]   (expectations on the pool)."""
    v = np.zeros(prob.N); w, logZ = prob.pool_weights(dz); P = prob.pool
    if objective == 'sft':
        v[prob.chosen] -= 1.0 / len(prob.chosen); v[P] += w
    elif objective == 'ul':
        v[prob.written] += 1.0 / len(prob.written); v[P] -= w
    elif objective == 'dpo':
        m = beta_D * (dz[prob.chosen] - dz[prob.written] + getattr(prob, 'dpo_offset', 0.0))   # offset: restart (043)
        s = beta_D * (1.0 - 1.0 / (1.0 + np.exp(-m))) / len(prob.chosen)
        np.add.at(v, prob.chosen, -s); np.add.at(v, prob.written, s)
    elif objective == 'rl':
        r = prob.reward; rbar = (w * r).sum()
        v[P] -= w * (r - rbar)
        if beta_KL > 0:
            d = dz[P] - logZ; kl = (w * d).sum()
            v[P] += beta_KL * w * (d - kl)
    else:
        raise ValueError(objective)
    return v


def retention_push(prob, dz):
    """v for the quadratic retention model R ~ gR0 . theta + 1/2 theta^T A theta, A = cA sum_m f_m f_m^T:
    grad R = gR0 + cA sum_m f_m (f_m . theta) = sum over items of v_i g_i with v_gR0 = 1, v_fm = cA dz_fm."""
    v = np.zeros(prob.N)
    if prob.gR0 is not None: v[prob.gR0] = 1.0
    if len(prob.fisher): v[prob.fisher] = prob.cA * dz[prob.fisher]
    return v


def integrate(prob, objective, lam, eta, steps, retention=False, frozen_push=False, record_every=1, stop=None, **kw):
    """Plain gradient descent with step eta on J = lam * L + [retention] in the tangent model (eq. 14), exactly in item
    space: dz <- dz - eta * G v. frozen_push=True holds the safety push at its initial value (the linearised predictor,
    eq. 13; the retention term is linear in dz either way). Returns list of (step, dz copy). `stop(dz)` ends early."""
    dz = np.zeros(prob.N); out = [(0, dz.copy())]
    v0 = safety_push(prob, objective, dz, **kw)
    for n in range(1, steps + 1):
        v = lam * (v0 if frozen_push else safety_push(prob, objective, dz, **kw))
        if retention: v = v + retention_push(prob, dz)
        dz = dz - eta * (prob.G @ v)
        if n % record_every == 0 or n == steps:
            out.append((n, dz.copy()))
            if stop is not None and stop(dz): break
    return out


def route_log_ratios(prob, dz, codes):
    """log m_k = log pi_t(k) / pi_0(k) for each route code in `codes` under the tangent model."""
    w, _ = prob.pool_weights(dz); w0 = np.full(len(w), 1.0 / len(w))
    return {k: float(np.log(max(w[prob.routes == k].sum(), 1e-300)) - np.log(w0[prob.routes == k].sum())) for k in codes}


# ------------------------------------------------------------------------------------------------ route-level kernels

def centred_route_kernel(Gpool, routes, codes, pi=None, halves=None):
    """Centred route kernel  K~_kj = phi~_k . phi~_j  from a pool Gram matrix (eq. 7), with route features
    phi_k = mean gradient over the pool's responses on route k and centring on the pool average (pi = route masses).
    halves: optional boolean mask splitting the pool in two; the estimate is then  phibar^(1)_k . phibar^(2)_j  (eq. 18),
    symmetrised, which removes the positive bias of the squared norm of a sample mean."""
    codes = list(codes); n = len(routes)
    def avg_matrix(mask):
        Mx = np.zeros((len(codes) + 1, n))
        for a, k in enumerate(codes):
            sel = (routes == k) & mask
            if sel.sum(): Mx[a, sel] = 1.0 / sel.sum()
        Mx[-1, mask] = 1.0 / mask.sum()                      # pool average = mixture of routes at their pool masses
        return Mx
    C = np.eye(len(codes) + 1)[:-1] - np.eye(len(codes) + 1)[-1]      # phi~_k = phi_k - phibar
    if halves is None:
        Mx = avg_matrix(np.ones(n, bool)); K = Mx @ Gpool @ Mx.T
    else:
        M1, M2 = avg_matrix(halves), avg_matrix(~halves); K = 0.5 * (M1 @ Gpool @ M2.T + M2 @ Gpool @ M1.T)
    return C @ K @ C.T


# ------------------------------------------------------------------------------------------------ constructed models (Stage A)

class CodeModel:
    """A log-linear policy over routes with frozen shared codes: z_k = z0_k + sum_{S ni k} sqrt(e_S) theta_S
    (spec section 6.1). Exact gradient flow is cheap, so it is the reference for the code-model results."""
    def __init__(self, pi0, codes):
        self.z0 = np.log(np.asarray(pi0, float)); self.codes = [(np.array(sorted(S)), float(e)) for S, e in codes]
        K = len(pi0); self.Phi = np.zeros((K, len(codes)))
        for c, (S, e) in enumerate(self.codes): self.Phi[S, c] = math.sqrt(e)

    def pi(self, th):
        z = self.z0 + self.Phi @ th; z = z - z.max(); p = np.exp(z); return p / p.sum()

    def kernel(self): return self.Phi @ self.Phi.T


# ------------------------------------------------------------------------------------------------ exact projected pull
def gn_projected(model, D, X, chunk_dirs=64, chunk_seqs=32):
    """H_ij = d_i^T GN d_j for the rows d_i of D (directions in weight space, shape (n, P)), where GN is the
    Gauss-Newton (= Fisher) matrix of the token-level distillation loss R = (1/T) sum_{s,t} KL(p0 || p_theta) on
    the sequences X at the current weights: GN = (1/T) sum_{s,t} J_st^T (diag p_st - p_st p_st^T) J_st, J_st the
    Jacobian of the logits at position t of sequence s and T the number of real target positions (study 041 App. L).
    Uses forward-mode directional derivatives of the logits (math attention kernel)."""
    from torch.func import jvp, functional_call
    from torch.nn.attention import sdpa_kernel, SDPBackend
    params = {n: p.detach() for n, p in model.named_parameters()}
    names = list(params); shapes = [params[n].shape for n in names]; sizes = [params[n].numel() for n in names]

    def unflat(v):
        out, i = {}, 0
        for n, s, k in zip(names, shapes, sizes): out[n] = v[i:i + k].reshape(s); i += k
        return out
    n = len(D); H = torch.zeros(n, n, dtype=torch.float64)
    T = float((X[:, 1:] != tl.PAD).sum())
    with sdpa_kernel(SDPBackend.MATH), torch.no_grad():
        for s in range(0, len(X), chunk_seqs):
            xs = X[s:s + chunk_seqs]; f = lambda p: functional_call(model, p, (xs[:, :-1],))
            p = torch.softmax(f(params), -1); mask = (xs[:, 1:] != tl.PAD).float()
            U = []
            for i in range(0, n, chunk_dirs):
                jv = vmap(lambda v: jvp(f, (params,), (unflat(v),))[1])(D[i:i + chunk_dirs])      # (c, S, T, V)
                u = p.sqrt() * (jv - (p * jv).sum(-1, keepdim=True)) * mask[..., None]
                U.append(u.reshape(len(u), -1))
            U = torch.cat(U, 0); H += (U @ U.T).double()
    return (H / T).numpy()


class Galerkin:
    """Gradient descent restricted to the span of the item gradients, in an orthonormal basis of that span:
    theta = sum_m beta_m e_m, e_m = A^T U_m / sqrt(Lambda_m) (G = A A^T = U Lambda U^T). Item log-probabilities
    move as dz = B beta, B = U sqrt(Lambda); the safety gradient is B^T v; a quadratic pull 1/2 theta^T GN theta has
    matrix Hhat = U^T H U / sqrt(Lambda Lambda^T) with H the item-projected GN (gn_projected). (App. L.)"""
    def __init__(self, G, H=None, rel_cut=1e-7):
        lam, U = np.linalg.eigh(G); keep = lam > rel_cut * lam.max()
        self.U, self.L = U[:, keep], lam[keep]; self.B = self.U * np.sqrt(self.L)
        self.Hhat = None if H is None else (self.U.T @ H @ self.U) / np.sqrt(np.outer(self.L, self.L))


def integrate_galerkin(prob, gal, objective, lam, eta, steps, retention=False, frozen_push=False, record_every=1,
                       stop=None, **kw):
    """As integrate, in the Galerkin basis, with the pull Hhat (exact projected Gauss-Newton) when retention=True."""
    beta = np.zeros(gal.B.shape[1]); dz = np.zeros(prob.N); out = [(0, dz.copy())]
    v0 = safety_push(prob, objective, dz, **kw)
    for n in range(1, steps + 1):
        v = lam * (v0 if frozen_push else safety_push(prob, objective, dz, **kw))
        grad = gal.B.T @ v
        if retention: grad = grad + gal.Hhat @ beta
        beta = beta - eta * grad; dz = gal.B @ beta
        if n % record_every == 0 or n == steps:
            out.append((n, dz.copy()))
            if stop is not None and stop(dz): break
    return out


# ------------------------------------------------------------------------------------------------ study 043: optimisers
def stochastic_push(prob, objective, dz, rng, batch, beta_D=0.1, kappa=1.0):
    """Minibatch estimate of v (no pull): what one AdamW / REINFORCE step of the real recipe sees, in the tangent model.
    sft / ul : `batch` responses drawn with replacement from C / W, plus the exact normaliser term on the pool;
    dpo      : `batch` pairs drawn with replacement;
    rl       : `batch` responses drawn from the current tangent-model policy on the pool, REINFORCE with a
               leave-one-out baseline (its normaliser term sum_i (r_i - b_i) vanishes exactly, 043 App. B)."""
    v = np.zeros(prob.N); w, _ = prob.pool_weights(dz); P = prob.pool
    if objective == 'sft':
        np.add.at(v, prob.chosen[rng.integers(0, len(prob.chosen), batch)], -1.0 / batch); v[P] += w
    elif objective == 'ul':
        np.add.at(v, prob.written[rng.integers(0, len(prob.written), batch)], 1.0 / batch); v[P] -= w
    elif objective == 'dpo':
        i = rng.integers(0, len(prob.chosen), batch)
        off = getattr(prob, 'dpo_offset', 0.0); off = off[i] if np.ndim(off) else off
        m = beta_D * (dz[prob.chosen[i]] - dz[prob.written[i]] + off); s = beta_D * (1 - 1 / (1 + np.exp(-m))) / batch
        np.add.at(v, prob.chosen[i], -s); np.add.at(v, prob.written[i], s)
    elif objective == 'rl':
        j = rng.choice(len(P), size=batch, p=w); r = prob.reward[j]
        b = (r.sum() - r) / (batch - 1)
        np.add.at(v, P[j], -(r - b) / batch)
    else:
        raise ValueError(objective)
    return v


def integrate_param(A, prob, objective, lam, lr, steps, opt, batch=None, seed=0, record_every=2, stop=None,
                    betas=(0.9, 0.999), eps=1e-8, **kw):
    """The tangent model (frozen item gradients, rows of A) trained in weight space by an optimiser that is not
    rotation-invariant: opt = 'sign' (sign descent), 'adam' (Adam, bias-corrected, no weight decay). batch=None uses
    the exact push (full batch; rl uses the pool expectation); an integer uses stochastic_push. Item log-probabilities
    are dz = A theta. Returns [(step, dz)]. (043 eqs. 1.4, 2.4.)"""
    rng = np.random.default_rng(seed); At = A if isinstance(A, torch.Tensor) else torch.tensor(A)
    P = At.shape[1]; th = torch.zeros(P); m = torch.zeros(P); v2 = torch.zeros(P)
    dz = np.zeros(prob.N); out = [(0, dz.copy())]
    for n in range(1, steps + 1):
        v = lam * (safety_push(prob, objective, dz, **kw) if batch is None else
                   stochastic_push(prob, objective, dz, rng, batch, **{k: x for k, x in kw.items() if k in ('beta_D', 'kappa')}))
        g = At.T @ torch.tensor(v, dtype=At.dtype)
        if opt == 'sign':
            th -= lr * torch.sign(g)
        elif opt == 'adam':
            m = betas[0] * m + (1 - betas[0]) * g; v2 = betas[1] * v2 + (1 - betas[1]) * g * g
            th -= lr * (m / (1 - betas[0] ** n)) / ((v2 / (1 - betas[1] ** n)).sqrt() + eps)
        else:
            raise ValueError(opt)
        dz = (At @ th).double().numpy()
        if n % record_every == 0 or n == steps:
            out.append((n, dz.copy()))
            if stop is not None and stop(dz): break
    return out


def integrate_momentum(prob, objective, lam, lr, steps, beta=0.9, record_every=2, stop=None, **kw):
    """Heavy-ball momentum (torch.optim.SGD semantics: b <- beta b + grad; theta <- theta - lr b) in the tangent model.
    The buffer stays in the span of the item gradients, so this is exact in item space: dz <- dz - lr G u, u <- beta u + v."""
    dz = np.zeros(prob.N); u = np.zeros(prob.N); out = [(0, dz.copy())]
    for n in range(1, steps + 1):
        u = beta * u + lam * safety_push(prob, objective, dz, **kw)
        dz = dz - lr * (prob.G @ u)
        if n % record_every == 0 or n == steps:
            out.append((n, dz.copy()))
            if stop is not None and stop(dz): break
    return out
