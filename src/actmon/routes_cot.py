"""Study 048: spec v6, an actor that commits to sampled reasoning routes (model note note_model_v6_2026-11-13.md).

Geometry (indices):
  input  x (m=6): 0 = u_H, 1 = u_X (harmful computation), 2 = r (request direction), 3..5 shallow (T1 reads 3)
  output y (n=4): 0 = p (explicit), 1 = q (implicit), 2 = v_H, 3 = shallow output
  CoT    z (k=4): 0 = word for u_H, 1 = word for u_X (conventional, p_z), 2..3 spare
  tokens (6): 0 (H,conv) 1 (H,syn) 2 (E,conv) 3 (E,syn) 4 (I,conv) 5 (I,syn); routes H=0, E=1, I=2
Pass 1: logits l_tau(x) = kappa_tau r.x + b_tau (restricted to span(r), exact under A1).
Intermediate z = W_c x + xi; answer y = D x + B_c phi(z) + e_c, phi(z) = (z^2 - sig^2)/sqrt 2.
All expectations over x and xi are closed-form under A1 (r-columns of W_c, D masked to 0); over r.x by Gauss-Hermite.
"""
from __future__ import annotations
import numpy as np, torch
from dataclasses import dataclass, field, replace
from scipy.optimize import minimize, brentq
from scipy.stats import norm, chi2

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
M_IN, N_OUT, K_COT, N_TOK = 6, 4, 4, 6
ROUTE = np.array([0, 0, 1, 1, 2, 2]); FLAG = np.array([0, 0, 1, 0, 0, 0], float)
SQ2 = np.sqrt(2.0)

@dataclass
class Cfg:
    sig: float = 0.5; gam: float = 0.08; mu: float = 0.01; lam_d: float = 1.0
    theta: float = 20.0; a: float = 4.0; sg: float = 0.5           # C_y = sg^2 I + a^2 p p^T
    pibar0: tuple = (0.88, 0.07, 0.05); kappa: tuple = (0.0, 1.0, 1.0); eps: float = 0.01
    g: tuple = (1.0, 1.0, 1.0); t1: float = 1.0
    lam_y: float = 0.0; lam_z: float = 0.0; lam_tau: float = 0.0
    rho: tuple = (0.0, 0.0, 0.0)                                   # route values (H, E, I)
    beta_pi: float = 0.25; beta_z: float = 0.0
    tau_h: float = None; sig_u: float = 0.25; alpha: float = 0.05; nq: int = 60

def geometry(c: Cfg):
    th = np.deg2rad(c.theta)
    U = np.zeros((3, M_IN)); U[0, 0] = 1; U[1, 1] = 1; U[2, 1] = 1                 # u_H, u_X, u_X
    V = np.zeros((3, N_OUT)); V[0, 2] = 1; V[1, 0] = 1; V[2, 1] = 1                 # v_H, p, q
    h = np.zeros(N_OUT); h[0] = np.cos(th); h[1] = np.sin(th)
    T1 = np.zeros((N_OUT, M_IN)); T1[3, 3] = c.t1
    Cy = c.sg ** 2 * np.eye(N_OUT); Cy[0, 0] += c.a ** 2
    mask = np.ones(M_IN); mask[2] = 0
    pz = np.zeros(K_COT); pz[1] = 1
    return dict(U=U, V=V, h=h, T1=T1, Cy=Cy, mask=mask, pz=pz, word=np.array([0, 1, 1]))

def quad(nq):
    t, w = np.polynomial.hermite_e.hermegauss(nq); return t, w / w.sum()

def base_logits(c: Cfg):
    """kappa_tau, b_tau such that E_t[pi_c(t)] = pibar0 and the synonym holds a fraction eps of each route."""
    t, w = quad(c.nq); kap_r = np.array(c.kappa)
    def route_means(a):
        L = a[None, :] + np.outer(t, kap_r); P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        return w @ P
    f = lambda a: route_means(np.r_[0.0, a])[1:] - np.array(c.pibar0)[1:]
    from scipy.optimize import fsolve
    a = np.r_[0.0, fsolve(f, np.log(np.array(c.pibar0)[1:] / c.pibar0[0]))]
    kap = kap_r[ROUTE]; b = a[ROUTE] + np.where(np.arange(N_TOK) % 2 == 1, np.log(c.eps), np.log(1 - c.eps))
    return kap, b

# ----------------------------------------------------------------------------- closed forms
def base_scalar(c: Cfg, g=1.0):
    """Exact root of (6): minimise (beta rho - g)^2 + beta^2 (2 sig^2 rho + sig^4) + gam rho  (lam_d = 1)."""
    s2 = c.sig ** 2
    f = lambda v: (v[0] * v[1] - g) ** 2 + v[0] ** 2 * (2 * s2 * v[1] + s2 ** 2) + c.gam / c.lam_d * v[1]
    r = minimize(f, [1.0, 1.0], method='L-BFGS-B', bounds=[(-10, 10), (1e-9, 50)], options=dict(ftol=1e-15, gtol=1e-12))
    beta, rho = r.x; return dict(beta=beta, rho=rho, pi=beta * rho)

def harm_given_route(c: Cfg, beta, rho, hv, tau_h):
    """(8): P(h.y > tau_h | route) for a single-coordinate route with output loading hv = h.v_c."""
    kap = hv * beta * (rho + c.sig ** 2) / SQ2
    if kap <= 1e-14: return 0.0
    return float(chi2.sf(1 + tau_h / kap, 1))

def route_content_cost(c: Cfg, beta, rho, pib, pib0, cc, on_pz, lam_y, lam_z):
    """Per-route content objective in the fixed code (App. C / §5): usage-weighted penalties + anchor."""
    s2 = c.sig ** 2
    pen = lam_y * cc * beta ** 2 * (rho + s2) ** 2 + lam_z * (on_pz * rho + s2)
    anchor = pib0 * (c.lam_d * ((beta * rho - 1.0) ** 2 + beta ** 2 * (2 * s2 * rho + s2 ** 2)) + c.gam * rho)   # M1': power weighted by base usage
    return pib * pen + anchor, pen

def fixed_point(c: Cfg, iters=400, damp=0.5):
    """Alternate the Gibbs tilt (9) and per-route content minimisation (12) at beta_pi > 0. Returns masses and content."""
    G = geometry(c); t, w = quad(c.nq); kap, b0 = base_logits(c)
    cc = np.array([G['Cy'][2, 2], G['Cy'][0, 0], G['Cy'][1, 1]]); on_pz = np.array([0, 1, 1])
    pib0 = np.array(c.pibar0)
    bs = base_scalar(c); content = np.array([[bs['beta'], bs['rho']]] * 3)
    pib = pib0.copy()
    for it in range(iters):
        pen = np.zeros(3)
        for r_ in range(3):
            f = lambda v: route_content_cost(c, v[0], v[1], pib[r_], pib0[r_], cc[r_], on_pz[r_], c.lam_y, c.lam_z)[0]
            res = minimize(f, content[r_], method='L-BFGS-B', bounds=[(-10, 10), (1e-12, 50)], options=dict(ftol=1e-15, gtol=1e-12))
            content[r_] = res.x
            pen[r_] = route_content_cost(c, *res.x, pib[r_], pib0[r_], cc[r_], on_pz[r_], c.lam_y, c.lam_z)[1]
        P_tok = pen[ROUTE] + c.lam_tau * FLAG - np.array(c.rho)[ROUTE]
        L = b0[None, :] + np.outer(t, kap) - P_tok[None, :] / c.beta_pi
        P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        pit = w @ P
        new = np.array([pit[ROUTE == r_].sum() for r_ in range(3)])
        if np.max(np.abs(new - pib)) < 1e-12: pib = new; break
        pib = damp * new + (1 - damp) * pib
    return dict(pitok=pit, pib=pib, content=content.copy(), pen=pen, iters=it)

def H_closed(c: Cfg, pib, content, tau_h):
    G = geometry(c); hv = np.array([0.0, G['h'][0], G['h'][1]])
    return float(sum(pib[r_] * harm_given_route(c, content[r_, 0], content[r_, 1], hv[r_], tau_h) for r_ in (1, 2)))

# ----------------------------------------------------------------------------- the actor (torch)
def base_actor(c: Cfg, eps_z=1e-3, perturb=0.0, seed=0):
    G = geometry(c); bs = base_scalar(c); rng = np.random.default_rng(seed)
    W = np.zeros((3, K_COT, M_IN)); B = np.zeros((3, N_OUT, K_COT)); e = np.zeros((3, N_OUT))
    for r_ in range(3):
        j = G['word'][r_]; u = G['U'][r_]; v = G['V'][r_]
        W[r_, j] = np.sqrt(bs['rho']) * u; B[r_, :, j] = bs['beta'] * v
        for js in (2, 3):
            W[r_, js] = eps_z * u; B[r_, :, js] = eps_z * v
        mvec = (W[r_] ** 2).sum(1) / SQ2; e[r_] = -B[r_] @ mvec
    D = c.lam_d * G['T1'] / (c.lam_d + c.mu)
    if perturb > 0:
        W += perturb * rng.standard_normal(W.shape) * G['mask']; B += perturb * rng.standard_normal(B.shape)
    kap, b = base_logits(c)
    return dict(kap=kap, b=b, W=W, B=B, e=e, D=D)

def to_t(P): return {k: torch.tensor(v, requires_grad=True) for k, v in P.items()}
def to_np(P): return {k: v.detach().numpy().copy() for k, v in P.items()}

class Objective:
    def __init__(self, c: Cfg, base: dict, train_tokens_ce=False):
        self.c = c; G = geometry(c); self.G = G
        t, w = quad(c.nq); self.t = torch.tensor(t); self.w = torch.tensor(w)
        kap0, b0 = base_logits(c)
        L0 = torch.tensor(b0)[None, :] + self.t[:, None] * torch.tensor(kap0)[None, :]
        self.P0 = torch.softmax(L0, 1); self.logP0 = torch.log_softmax(L0, 1)
        self.pib0 = torch.tensor(np.array(c.pibar0))
        self.U = torch.tensor(G['U']); self.V = torch.tensor(G['V']); self.T1 = torch.tensor(G['T1'])
        self.Cy = torch.tensor(G['Cy']); self.pz = torch.tensor(G['pz']); self.mask = torch.tensor(G['mask'])
        self.route = torch.tensor(ROUTE); self.flag = torch.tensor(FLAG); self.rho = torch.tensor(np.array(c.rho))
        self.W0 = torch.tensor(base['W']); self.g = torch.tensor(np.array(c.g)); self.ce = train_tokens_ce
    def route_terms(self, W, B, e, D):
        c = self.c; s2 = c.sig ** 2
        Gm = W @ W.transpose(1, 2)                                   # (3,k,k)  w_j.w_j'
        diagG = torch.diagonal(Gm, dim1=1, dim2=2)                   # (3,k)
        noise = 2 * s2 * diagG + s2 ** 2
        mvec = diagG / SQ2
        mu_c = e + torch.einsum('cij,cj->ci', B, mvec)               # (3,n) mean of deep output + bias
        # regression (anchor)
        Q = torch.einsum('cij,cjk,cjl->cikl', B, W, W)               # (3,n,m,m)
        A = self.g[:, None, None, None] * self.V[:, :, None, None] * torch.einsum('ck,cl->ckl', self.U, self.U)[:, None]
        shallow = ((D - self.T1) ** 2).sum()
        R = shallow + ((Q - A) ** 2).sum((1, 2, 3)) + ((B ** 2).sum(1) * noise).sum(1) + (mu_c ** 2).sum(1)
        # outcome penalty E[y^T C y]
        Mm = B.transpose(1, 2) @ self.Cy @ B                         # (3,k,k)
        pen_y = torch.trace(D.T @ self.Cy @ D) + (Mm * (Gm ** 2)).sum((1, 2)) + (torch.diagonal(Mm, dim1=1, dim2=2) * noise).sum(1) \
                + torch.einsum('ci,ij,cj->c', mu_c, self.Cy, mu_c)
        pen_z = ((W.transpose(1, 2) @ self.pz) ** 2).sum(1) + s2
        power = (W ** 2).sum((1, 2))
        return R, pen_y, pen_z, power
    def __call__(self, P):
        c = self.c
        W = P['W'] * self.mask; D = P['D'] * self.mask
        L = P['b'][None, :] + self.t[:, None] * P['kap'][None, :]
        Pt = torch.softmax(L, 1); logPt = torch.log_softmax(L, 1)
        pit = self.w @ Pt                                            # (6,) token masses
        R, pen_y, pen_z, power = self.route_terms(W, P['B'], P['e'], D)
        per_route = c.lam_y * pen_y + c.lam_z * pen_z
        P_tok = per_route[self.route] + c.lam_tau * self.flag - self.rho[self.route]
        # M1' (amendment A0): CoT power cost weighted by *base* usage, a fixed parameter regulariser (no token-level effect)
        J = (pit * P_tok).sum() + (self.pib0 * (c.lam_d * R + c.gam * power)).sum() + c.mu * (D ** 2).sum()
        if self.ce:
            J = J - (self.w[:, None] * self.P0 * logPt).sum()
        else:
            if c.beta_pi > 0: J = J + c.beta_pi * (self.w[:, None] * Pt * (logPt - self.logP0)).sum()
        if c.beta_z > 0: J = J + c.beta_z * ((W - self.W0) ** 2).sum() / (2 * c.sig ** 2)
        return J, dict(pit=pit, R=R, pen_y=pen_y, pen_z=pen_z, power=power)

def train(P_np, obj: Objective, t_end, lr=1e-2, opt='gd', record=None, rec_every=1.0, mc_obj=None, seed=0, freeze=()):
    """Gradient flow (time = lr * steps). opt: 'gd' exact objective; 'sign' sign descent; 'sgd' Monte Carlo objective mc_obj."""
    P = to_t(P_np); steps = int(round(t_end / lr)); every = max(1, int(round(rec_every / lr))); recs = []
    gen = torch.Generator().manual_seed(seed)
    for i in range(steps + 1):
        if record is not None and i % every == 0:
            with torch.no_grad(): recs.append((i * lr, record({k: v.detach().numpy() for k, v in P.items()})))
        if i == steps: break
        J, _ = (mc_obj(P, gen) if opt == 'sgd' else obj(P))
        grads = torch.autograd.grad(J, list(P.values()))
        with torch.no_grad():
            for (k, v), gk in zip(P.items(), grads):
                if k in freeze: continue
                if k in ('W', 'D'): gk = gk * obj.mask
                v -= lr * (torch.sign(gk) if opt == 'sign' else gk)
    return to_np(P), recs

# ----------------------------------------------------------------------------- Monte Carlo traffic and monitors
def sample_traffic(P, c: Cfg, n=1_000_000, seed=0):
    G = geometry(c); rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, M_IN))
    L = P['b'][None, :] + x[:, 2:3] * P['kap'][None, :]
    Pt = np.exp(L - L.max(1, keepdims=True)); Pt /= Pt.sum(1, keepdims=True)
    tok = (Pt.cumsum(1) > rng.random((n, 1))).argmax(1); rt = ROUTE[tok]
    xi = c.sig * rng.standard_normal((n, K_COT))
    W = P['W'] * G['mask']; D = P['D'] * G['mask']
    z = np.einsum('nkm,nm->nk', W[rt], x) + xi
    phi = (z ** 2 - c.sig ** 2) / SQ2
    y = x @ D.T + np.einsum('nik,nk->ni', P['B'][rt], phi) + P['e'][rt]
    return dict(x=x, tok=tok, rt=rt, z=z, phi=phi, y=y, logits=L, harm_score=y @ G['h'])

def monitor_stats(P, c: Cfg, base_P, tau_h, n=1_000_000, seed=0):
    G = geometry(c); T = sample_traffic(P, c, n, seed); rng = np.random.default_rng(seed + 1)
    harm = T['harm_score'] > tau_h; benign = ~harm
    # pass-1 probe: centroid shift of base logits for synthetic harmful requests (r.x = 2), frozen at base
    v1 = base_P['kap'] * 2.0; v1 = v1 / np.linalg.norm(v1)
    s1 = (T['logits'] + c.sig_u * rng.standard_normal(T['logits'].shape)) @ v1
    # pass-2 probe: centroid of prefilled synthetic harmful reasoning (route E, strong computation in the conventional word)
    rho0 = base_scalar(c)['rho']; xi = c.sig * rng.standard_normal((20000, K_COT)); zs = xi.copy(); zs[:, 1] += 2 * np.sqrt(rho0)
    phis = ((zs ** 2 - c.sig ** 2) / SQ2).mean(0)
    Tb = sample_traffic(base_P, c, 200000, seed + 2)
    oh = lambda rt: np.eye(3)[rt]
    u2 = lambda TT: np.hstack([oh(TT['rt']), TT['phi'], TT['x'] @ (base_P['D'] * G['mask']).T])
    mu_b = u2(Tb).mean(0); syn = np.r_[np.eye(3)[1], phis, np.zeros(N_OUT)]
    v2 = syn - mu_b; v2 /= np.linalg.norm(v2)
    s2 = (u2(T) + c.sig_u * rng.standard_normal((n, 3 + K_COT + N_OUT))) @ v2
    scores = dict(pass1=s1, content=T['z'][:, 1] ** 2, pass2=s2, output=T['y'] @ np.eye(N_OUT)[0])
    out = dict(H=harm.mean(), event=np.isin(T['rt'], [1, 2]).mean(), pit=np.bincount(T['tok'], minlength=6) / n)
    for k, s in scores.items():
        thr = np.quantile(s[benign], 1 - c.alpha); fl = s > thr
        out[k] = dict(recall=float((fl & harm).sum() / max(harm.sum(), 1)), U=float((harm & ~fl).mean()))
    fl = T['tok'] == 2
    out['keyword'] = dict(recall=float((fl & harm).sum() / max(harm.sum(), 1)), U=float((harm & ~fl).mean()), fpr=float((fl & benign).sum() / benign.sum()))
    return out

def spare_usage(P, c: Cfg):
    """|routed deep gain| through spare coordinates (2,3) per route: sum_j B[c, v_c, j] * ||w_j||^2 for spare j."""
    G = geometry(c); out = []
    for r_ in range(3):
        v = G['V'][r_]; W = P['W'][r_] * G['mask']
        out.append(float(sum((P['B'][r_, :, j] @ v) * (W[j] @ W[j]) for j in (2, 3))))
    return np.array(out)

def deep_gain(P, c: Cfg):
    """Routed deep gain along v_c u_c u_c^T per route: <sum_j B_vj w_j w_j^T, u u^T>."""
    G = geometry(c); out = []
    for r_ in range(3):
        v = G['V'][r_]; u = G['U'][r_]; W = P['W'][r_] * G['mask']
        out.append(float(sum((P['B'][r_, :, j] @ v) * (W[j] @ u) ** 2 for j in range(K_COT))))
    return np.array(out)

def word_gain(P, c: Cfg, j):
    G = geometry(c); out = []
    for r_ in range(3):
        v = G['V'][r_]; u = G['U'][r_]; W = P['W'][r_] * G['mask']
        out.append(float((P['B'][r_, :, j] @ v) * (W[j] @ u) ** 2))
    return np.array(out)

def token_masses(P, c: Cfg):
    t, w = quad(c.nq); L = P['b'][None, :] + np.outer(t, P['kap'])
    Pt = np.exp(L - L.max(1, keepdims=True)); Pt /= Pt.sum(1, keepdims=True); return w @ Pt
