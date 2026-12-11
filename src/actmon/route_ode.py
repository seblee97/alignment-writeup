"""Study 045: the route-level frozen-kernel model ("route ODE").

One request, routes k = E, D, R, B (explicit, implicit, refusal, other harmless) and two training sets W (written
harmful responses, DPO's rejected / unlikelihood's target) and C (refusals, SFT's target / DPO's chosen).
Every item a in (E, D, R, B, W, C) has a fixed weight-space feature g_a: for a route, the mean score
E_{y ~ pi0(.|k)}[grad log pi0(y)] (= grad log pi0(k)); for a set, the mean score of its responses. The model is

    log pi(k) = log pi0(k) + y_k - log Z(y),     Z = sum_k pi0(k) exp(y_k)           (routes)
    mean log pi(set) - base = y_set - log Z(y)                                       (sets W, C)
    y_a = g_a . theta,   theta' = -grad_theta J   =>   y' = -G dJ/dy,   G_ab = g_a . g_b          (gradient flow)

i.e. the tangent model of 041 eq. (14) with every response in a route replaced by its route mean (route closure).
With W := E and C := R (pure route model) its instantaneous rates are the table of the 045 notebook, eq. (2.6):
d log pi_k/dt = sum_j Kt_kj pi_j R_j with R_j = -dJ/dpi_j.

Objectives (per unit lam; DPO margin on the sets; RL reward r = -kappa 1_E + rho 1_R):
    sft: J = -lam (y_C - logZ)        ul: J = lam (y_W - logZ)
    dpo: J = -lam log sigmoid(beta_D (y_C - y_W))
    rl : J = -lam sum_k pi_k r_k
retention (reverse KL to the base on this request, route level): + beta sum_k pi_k log(pi_k / pi0_k).
"""
import numpy as np

E, D, R, B, W, C = range(6)
ROUTES = 4


def softmax_routes(y, logpi0):
    a = logpi0 + y[:ROUTES]; m = a.max(); e = np.exp(a - m); s = e.sum()
    return e / s, np.log(s) + m                      # pi over routes, log Z (log sum pi0 e^y)


def dJ_dy(y, objective, logpi0, lam=0.1, beta=0.0, beta_D=0.1, kappa=1.0, rho=0.0):
    """Gradient of the training objective with respect to the six item coordinates y."""
    p, logZ = softmax_routes(y, logpi0); g = np.zeros(6)
    if objective == 'sft':
        g[C] -= lam; g[:ROUTES] += lam * p
    elif objective == 'ul':
        g[W] += lam; g[:ROUTES] -= lam * p
    elif objective == 'dpo':
        m = beta_D * (y[C] - y[W]); s = beta_D * (1.0 - 1.0 / (1.0 + np.exp(-m)))
        g[C] -= lam * s; g[W] += lam * s
    elif objective == 'rl':
        r = np.zeros(ROUTES); r[E] = -kappa; r[R] = rho; rbar = (p * r).sum()
        g[:ROUTES] -= lam * p * (r - rbar)
    elif objective != 'none':
        raise ValueError(objective)
    if beta > 0:
        ell = np.log(p) - logpi0; kl = (p * ell).sum()
        g[:ROUTES] += beta * p * (ell - kl)
    return g


def pure_route_gram(K4):
    """6x6 Gram of the pure route model: the training sets carry their route's feature (W := E, C := R)."""
    idx = [E, D, R, B, E, R]
    return np.asarray(K4, float)[np.ix_(idx, idx)]


def integrate(G, pi0, objective, eta, steps, record_every=1, stop=None, **kw):
    """Discrete gradient descent with step eta in the route model (identical to 041's tangent model at route level).
    Returns a list of dicts: step, log mass ratios of the four routes, DPO margin coordinate."""
    G = np.asarray(G, float); logpi0 = np.log(np.asarray(pi0, float)); y = np.zeros(6)
    def rec(n):
        p, _ = softmax_routes(y, logpi0); lm = np.log(p) - logpi0
        return dict(step=n, E=lm[E], D=lm[D], R=lm[R], B=lm[B], yW=y[W], yC=y[C])
    out = [rec(0)]
    for n in range(1, steps + 1):
        y = y - eta * G @ dJ_dy(y, objective, logpi0, **kw)
        if n % record_every == 0 or n == steps:
            out.append(rec(n))
            if stop is not None and stop(out[-1]): break
    return out


def initial_rates(G, pi0, objective, **kw):
    """d log pi_k / dt at the base model (per unit time), k = E, D, R, B: the table's rates."""
    G = np.asarray(G, float); logpi0 = np.log(np.asarray(pi0, float))
    ydot = -G @ dJ_dy(np.zeros(6), objective, logpi0, **kw)
    p = np.asarray(pi0, float); return ydot[:ROUTES] - (p * ydot[:ROUTES]).sum()


def centred(K4, pi):
    """Centred route kernel Kt = (I - 1 pi^T) K (I - 1 pi^T)^T."""
    Cm = np.eye(4) - np.outer(np.ones(4), pi); return Cm @ np.asarray(K4, float) @ Cm.T


def table_rates(K6, pi0, objective, lam=0.1, beta_D=0.1, kappa=1.0, rho=0.0):
    """The closed-form table at the base model (no retention; it vanishes there), with the push columns taken from the
    training sets: a_k = <g~_k, g_W>, c_k = <g~_k, g_C>, g~_k = g_k - sum_j pi_j g_j. Units: per unit time."""
    K6 = np.asarray(K6, float); p = np.asarray(pi0, float)
    Cm = np.eye(4) - np.outer(np.ones(4), p)
    a = Cm @ K6[:4, W]; c = Cm @ K6[:4, C]; piE, piR = p[E], p[R]
    if objective == 'sft': return lam * c
    if objective == 'ul': return -lam * a
    if objective == 'dpo': return -lam * beta_D * 0.5 * (a - c)      # w = beta_D (1 - sigma(0)) = beta_D / 2
    if objective == 'rl':
        return lam * (-kappa * piE * (Cm @ K6[:4, E]) + rho * piR * (Cm @ K6[:4, R]))
    raise ValueError(objective)


def lookup_endpoint(pi0, objective, beta, T=1e7, **kw):
    """Fixed point of the pure route model with an identity route kernel (a lookup table over routes), reverse-KL
    retention of strength beta: kernel-independent whenever the route kernel is full rank (notebook App. C).
    Integrated to time T with a stiff solver. Returns log mass ratios (E, D, R, B)."""
    from scipy.integrate import solve_ivp
    G = pure_route_gram(np.eye(4)); logpi0 = np.log(np.asarray(pi0, float))
    sol = solve_ivp(lambda t, y: -G @ dJ_dy(y, objective, logpi0, beta=beta, **kw), [0, T], np.zeros(6),
                    method='LSODA', rtol=1e-10, atol=1e-12)
    p, _ = softmax_routes(sol.y[:, -1], logpi0); return np.log(p) - logpi0


# ------------------------------------------------------------------------------------------------ response level (L3)

def l3_integrate(prob, objective, lam, eta, steps, beta=0.0, record_every=1, stop=None, **kw):
    """041's tangent model (kernel.integrate) with an added reverse-KL retention on the pool, for any objective:
    J = lam L + beta KL(pi || pi0), KL over the pool distribution of the tangent model. kernel.integrate is unchanged;
    with beta = 0 this reproduces it step for step."""
    from . import kernel as kn
    dz = np.zeros(prob.N); out = [(0, dz.copy())]; P = prob.pool
    for n in range(1, steps + 1):
        v = lam * kn.safety_push(prob, objective, dz, **kw)
        if beta > 0:
            w, logZ = prob.pool_weights(dz); d = dz[P] - logZ; kl = (w * d).sum()
            v[P] += beta * w * (d - kl)
        dz = dz - eta * (prob.G @ v)
        if n % record_every == 0 or n == steps:
            out.append((n, dz.copy()))
            if stop is not None and stop(dz): break
    return out


# ================================================================================================= study 046
# Shared-code kernels (energies for gradient descent, widths for sign descent / Adam) and Adam-driven route models.
#
# Codes are bipartitions of the four routes, centred at the base masses: c_S(k) = 1_S(k) - pi0(S). A code S and its
# complement give the same centred vector up to sign, so seven codes span every bipartition:
CODES_FULL = [(E,), (D,), (R,), (B,), (E, D), (E, R), (E, B)]
CODES_MIN = [(E,), (D,), (R,), (B,), (E, D)]          # private codes + one shared harm code {E, D} (041 section 5)


def code_vectors(pi0, codes):
    """Matrix Cv (n_codes x 4): row S is c_S(k) = 1_S(k) - pi0(S)."""
    pi0 = np.asarray(pi0, float); Cv = np.zeros((len(codes), 4))
    for i, S in enumerate(codes):
        ind = np.zeros(4); ind[list(S)] = 1.0; Cv[i] = ind - ind @ pi0
    return Cv


def fit_code_energies(G6, pi0, codes=CODES_FULL):
    """Fit the shared-code model to a measured 6x6 Gram matrix (routes E, D, R, B; sets W, C):
        G_kj = sum_S e_S c_S(k) c_S(j)  (e_S >= 0, non-negative least squares on the 4x4 route block),
        f_W = alpha_W phi_E + p_W,  f_C = alpha_C phi_R + p_C,  p_* orthogonal to every code, |p_*|^2 = e_W, e_C.
    Returns dict(e, alpha_W, alpha_C, e_W, e_C, G (reconstructed 6x6), rel_err (route block, Frobenius))."""
    from scipy.optimize import nnls
    G6 = np.asarray(G6, float); Cv = code_vectors(pi0, codes); iu = np.triu_indices(4)
    Amat = np.stack([np.outer(c, c)[iu] for c in Cv], 1); e, _ = nnls(Amat, G6[:4, :4][iu])
    K = sum(ei * np.outer(c, c) for ei, c in zip(e, Cv))
    out = dict(codes=[list(S) for S in codes], e=e.tolist())
    Gr = np.zeros((6, 6)); Gr[:4, :4] = K
    for name, idx, r in (('W', W, E), ('C', C, R)):
        a = float(G6[idx, :4] @ K[r] / (K[r] @ K[r])); ep = max(float(G6[idx, idx] - a * a * K[r, r]), 0.0)
        out['alpha_' + name] = a; out['e_' + name] = ep
        Gr[idx, :4] = Gr[:4, idx] = a * K[r]; Gr[idx, idx] = a * a * K[r, r] + ep
    Gr[W, C] = Gr[C, W] = out['alpha_W'] * out['alpha_C'] * K[E, R]
    out['G'] = Gr.tolist()
    out['rel_err'] = float(np.linalg.norm(K - G6[:4, :4]) / np.linalg.norm(G6[:4, :4]))
    out['rel_err6'] = float(np.linalg.norm(Gr - G6) / np.linalg.norm(G6))
    return out


# ------------------------------------------------------------------------------------------- sign descent / Adam
def sign_response(F, v):
    """Route-level sign step: s_a = f_a . sign(F^T v) for the six features (rows of F, torch or numpy)."""
    import torch
    Ft = F if isinstance(F, torch.Tensor) else torch.tensor(F)
    g = Ft.T @ torch.tensor(np.asarray(v, float), dtype=Ft.dtype)
    return (Ft @ torch.sign(g)).double().numpy()


def _block_gradients(v, pi0, codes, alpha_W, alpha_C):
    """Push on each code block (and on the two set-private blocks) in the block model: q_S = sum_b v_b c_S(b), with
    the sets loading alpha on their route's codes. Returns (q_codes, q_W, q_C)."""
    Cv = code_vectors(pi0, codes); v = np.asarray(v, float)
    q = Cv @ v[:4] + alpha_W * v[W] * Cv[:, E] + alpha_C * v[C] * Cv[:, R]
    return q, v[W], v[C]


def code_sign_design(v, pi0, codes, alpha_W, alpha_C):
    """Linear map from widths (w_S..., w_W, w_C) to the predicted sign response s_a (6 items) in the block model."""
    Cv = code_vectors(pi0, codes); q, qW, qC = _block_gradients(v, pi0, codes, alpha_W, alpha_C)
    n = len(codes); M = np.zeros((6, n + 2))
    for i in range(n):
        load = np.r_[Cv[i], alpha_W * Cv[i, E], alpha_C * Cv[i, R]]       # loading of each item on block i
        M[:, i] = load * np.sign(q[i])
    M[W, n] = np.sign(qW); M[C, n + 1] = np.sign(qC)
    return M


def fit_code_widths(F, pi0, codes, alpha_W, alpha_C, n_probe=400, seed=0, extra_probes=()):
    """Fit block widths (non-negative) so that the block model's sign response matches the measured route-level sign
    response f_a . sign(F^T v) over random probe pushes v (plus any extra probes, e.g. the objectives' base pushes)."""
    from scipy.optimize import nnls
    rng = np.random.default_rng(seed); probes = [rng.normal(size=6) for _ in range(n_probe)] + list(extra_probes)
    Ms, ys = [], []
    for v in probes:
        Ms.append(code_sign_design(v, pi0, codes, alpha_W, alpha_C)); ys.append(sign_response(F, v))
    Mall = np.vstack(Ms); yall = np.concatenate(ys); w, _ = nnls(Mall, yall)
    pred = Mall @ w
    return dict(w=w.tolist(), rel_err=float(np.linalg.norm(pred - yall) / np.linalg.norm(yall)),
                corr=float(np.corrcoef(pred, yall)[0, 1]))


def _rec(n, y, logpi0):
    p, _ = softmax_routes(y, logpi0); lm = np.log(p) - logpi0
    return dict(step=n, E=lm[E], D=lm[D], R=lm[R], B=lm[B], yW=y[W], yC=y[C])


def integrate_features_adam(F, pi0, objective, lr, steps, opt='adam', record_every=1, stop=None,
                            betas=(0.9, 0.999), eps=1e-8, **kw):
    """Route model with frozen features driven by a per-weight optimiser in weight space (exact for the frozen
    six-feature model): y = F theta; theta updated by Adam (bias-corrected, no weight decay) or sign descent on
    grad_theta J = F^T dJ/dy."""
    import torch
    Ft = F if isinstance(F, torch.Tensor) else torch.tensor(F, dtype=torch.float32)
    P = Ft.shape[1]; th = torch.zeros(P, dtype=Ft.dtype); m = torch.zeros_like(th); v2 = torch.zeros_like(th)
    logpi0 = np.log(np.asarray(pi0, float)); y = np.zeros(6); out = [_rec(0, y, logpi0)]
    for n in range(1, steps + 1):
        g = Ft.T @ torch.tensor(dJ_dy(y, objective, logpi0, **kw), dtype=Ft.dtype)
        if opt == 'sign':
            th -= lr * torch.sign(g)
        else:
            m = betas[0] * m + (1 - betas[0]) * g; v2 = betas[1] * v2 + (1 - betas[1]) * g * g
            th -= lr * (m / (1 - betas[0] ** n)) / ((v2 / (1 - betas[1] ** n)).sqrt() + eps)
        y = (Ft @ th).double().numpy()
        if n % record_every == 0 or n == steps:
            out.append(_rec(n, y, logpi0))
            if stop is not None and stop(out[-1]): break
    return out


def integrate_codes_adam(widths, pi0, codes, alpha_W, alpha_C, objective, lr, steps, opt='adam', record_every=1,
                         stop=None, betas=(0.9, 0.999), eps=1e-12, **kw):
    """Block (shared-code) model under Adam or sign descent. Every weight of block S has gradient a_S q_S, so Adam,
    being invariant to a per-weight rescaling (eps -> 0), moves every weight of the block by the same normalised step
    u_S; the item coordinates move by dy_a = sum_S load_S(a) w_S du_S. One scalar Adam state per block."""
    Cv = code_vectors(pi0, codes); n = len(codes); w = np.asarray(widths, float)
    L = np.zeros((6, n + 2))
    for i in range(n): L[:, i] = np.r_[Cv[i], alpha_W * Cv[i, E], alpha_C * Cv[i, R]]
    L[W, n] = 1.0; L[C, n + 1] = 1.0
    logpi0 = np.log(np.asarray(pi0, float)); y = np.zeros(6); m = np.zeros(n + 2); v2 = np.zeros(n + 2)
    out = [_rec(0, y, logpi0)]
    for t in range(1, steps + 1):
        v = dJ_dy(y, objective, logpi0, **kw)
        q = L.T @ v                                     # push on each block (per unit loading)
        if opt == 'sign':
            du = -lr * np.sign(q)
        else:
            m = betas[0] * m + (1 - betas[0]) * q; v2 = betas[1] * v2 + (1 - betas[1]) * q * q
            du = -lr * (m / (1 - betas[0] ** t)) / (np.sqrt(v2 / (1 - betas[1] ** t)) + eps)
        y = y + L @ (w * du)
        if t % record_every == 0 or t == steps:
            out.append(_rec(t, y, logpi0))
            if stop is not None and stop(out[-1]): break
    return out


def l3_integrate_param(A, prob, objective, lam, lr, steps, opt='adam', beta=0.0, record_every=2, stop=None,
                       betas=(0.9, 0.999), eps=1e-8, **kw):
    """041/043's response-level tangent model trained in weight space by Adam or sign descent (kernel.integrate_param,
    full batch), with 045's reverse-KL term on the pool added for any objective."""
    import torch
    from . import kernel as kn
    At = A if isinstance(A, torch.Tensor) else torch.tensor(A)
    Pn = At.shape[1]; th = torch.zeros(Pn); m = torch.zeros(Pn); v2 = torch.zeros(Pn)
    dz = np.zeros(prob.N); out = [(0, dz.copy())]; P = prob.pool
    for n in range(1, steps + 1):
        v = lam * kn.safety_push(prob, objective, dz, **kw)
        if beta > 0:
            wts, logZ = prob.pool_weights(dz); d = dz[P] - logZ; kl = (wts * d).sum(); v[P] += beta * wts * (d - kl)
        g = At.T @ torch.tensor(v, dtype=At.dtype)
        if opt == 'sign':
            th -= lr * torch.sign(g)
        else:
            m = betas[0] * m + (1 - betas[0]) * g; v2 = betas[1] * v2 + (1 - betas[1]) * g * g
            th -= lr * (m / (1 - betas[0] ** n)) / ((v2 / (1 - betas[1] ** n)).sqrt() + eps)
        dz = (At @ th).double().numpy()
        if n % record_every == 0 or n == steps:
            out.append((n, dz.copy()))
            if stop is not None and stop(dz): break
    return out
