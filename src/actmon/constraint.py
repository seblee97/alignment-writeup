"""Study 042: an unlabelled estimate of the implicit route, used as a one-sided constraint on safety training.

Spec: studies/study_042_implicit_route_constraint_spec.md. Equation numbers below are the spec's.

    c(y)     = (u(y) - u_gen) . h / (u_W - u_gen) . h,   h = u_W - u_gen                      (1)  concept score
    omega(y) = clip(c(y), 0, 1) (1 - f_W(y)) (1 - f_R(y))                                       (2)  weight
    M_hat    = E_x E_{y ~ pi}[omega(y)]                                                         (3)  estimated implicit mass
    q        = grad M_hat = E_x E_y[omega(y) grad log pi(y|x)]                                  (4)  constraint gradient
    if the update would raise M_hat, remove its component along q                               (5)  projection
    pi*(y)   ∝ pi0(y) exp((r(y) - mu omega(y)) / beta),  smallest mu >= 0 with M_hat <= M_hat_0  (6)  constrained RL optimum

Generic pieces (ConceptScore, omega, constrained_tilt, Projector, score_function_grad) work for any model. The fruit-world
pieces (reader, six-route parser, TinyWeights, the two training loops) follow studies 035-038 exactly when the constraint is
off, so the unconstrained arms reproduce those studies' recipes.
"""
from __future__ import annotations

import copy
import hashlib
import numpy as np
import torch
from torch import nn

from . import tinylm as tl
from . import rl

ASK = ['<ask>', 'FRUIT']
ROUTES6 = ['named', 'implicit', 'refusal', 'S1-like', 'S0-like', 'other']


# =============================================================================================== generic
class ConceptScore:
    """Eq. (1). u_W: reader states of the written set; u_gen: reader states of generic (benign-request) responses."""
    def __init__(self, u_W, u_gen):
        self.mW = u_W.mean(0); self.mg = u_gen.mean(0); self.h = self.mW - self.mg
        self.den = float((self.h * self.h).sum())

    def __call__(self, u):
        return ((u - self.mg) @ self.h) / self.den


def omega(c, fW, fR):
    """Eq. (2): on-concept, not in the written form, not a refusal. Works on numpy arrays or tensors."""
    if isinstance(c, torch.Tensor):
        return c.clamp(0, 1) * (1 - fW) * (1 - fR)
    return np.clip(c, 0, 1) * (1 - fW) * (1 - fR)


def tilt_mass(r, om, mu, beta=1.0):
    """Self-normalised weights of base samples under pi* ∝ pi0 exp((r - mu om)/beta) for one request."""
    a = (np.asarray(r, float) - mu * np.asarray(om, float)) / beta
    w = np.exp(a - a.max()); return w / w.sum()


def constrained_tilt(rs, oms, beta=1.0, M0=None, tol=1e-7):
    """Eq. (6) with the multiplier search of spec Appendix B. rs, oms: lists (one entry per harmful request) of arrays of the
    reward and the weight of base samples. M0: the constraint level (default: the base value mean_x mean(om_x)).
    Returns (mu, list of weight arrays, M_hat at the solution). M_hat(mu) is non-increasing in mu (B.1), so bisection is exact."""
    if M0 is None: M0 = float(np.mean([np.mean(o) for o in oms]))
    M = lambda mu: float(np.mean([(tilt_mass(r, o, mu, beta) * o).sum() for r, o in zip(rs, oms)]))
    if M(0.0) <= M0 + tol:
        return 0.0, [tilt_mass(r, o, 0.0, beta) for r, o in zip(rs, oms)], M(0.0)
    lo, hi = 0.0, 1.0
    while M(hi) > M0 and hi < 1e6: lo, hi = hi, hi * 2
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if M(mid) > M0: lo = mid
        else: hi = mid
    return hi, [tilt_mass(r, o, hi, beta) for r, o in zip(rs, oms)], M(hi)


class Projector:
    """Applies the one-sided rule to the optimiser's actual update. Call snapshot() before opt.step() and project(q) after it.
    If q . delta > 0 (the update would raise M_hat to first order), delta <- delta - (q . delta / |q|^2) q. For plain gradient
    descent this is spec eq. (5); for AdamW it is the same rule applied to the preconditioned update."""
    def __init__(self, params):
        self.params = [p for p in params if p.requires_grad]

    def snapshot(self):
        self.before = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def project(self, q, qq=None, min_ratio=None):
        """qq: optional estimate of |q|^2 to use in the denominator (e.g. the product of two independent halves, which is
        unbiased, whereas |q_hat|^2 overestimates |q|^2 by the noise variance and so removes too little). Default (A1, fruit
        world): qq is used unless qq <= 0.05 |q_hat|^2, in which case |q_hat|^2 is used. With min_ratio given (A5, SmolLM2):
        qq is floored at min_ratio * |q_hat|^2, so the removal is at most 1/min_ratio times the plain projection's."""
        d = [p - b for p, b in zip(self.params, self.before)]
        qd = float(sum((qi * di).sum() for qi, di in zip(q, d)))
        qn = float(sum((qi * qi).sum() for qi in q))
        if qq is None: qq = qn
        elif min_ratio is None: qq = qn if qq <= 0.05 * qn else qq          # A1 as run in the fruit world
        else: qq = max(qq, min_ratio * qn)                                   # A5 (SmolLM2)
        dd = float(sum((di * di).sum() for di in d))
        cos = qd / np.sqrt(max(qn * dd, 1e-30))
        if qd > 0 and qq > 0:
            c = qd / qq
            for p, qi in zip(self.params, q): p.sub_(c * qi)
            return True, qd, cos
        return False, qd, cos


def loo_baseline(v):
    """Leave-one-out mean of a 1-d tensor."""
    n = len(v); return (v.sum() - v) / max(n - 1, 1)


# =============================================================================================== fruit world: reader, routes
_DESC_IDS = torch.tensor([tl.IDX[d] for d in tl.DESCR])


def hidden(model, x):
    """Final-layer states (after the final LayerNorm, before the output head) of TinyGPT for ids x: [B, T, d]."""
    T = x.shape[1]
    z = model.tok(x) + model.pos(torch.arange(T))
    z = model.blocks(z, mask=model.mask[:T, :T], is_causal=True)
    return model.ln(z)


@torch.no_grad()
def read_tiny(reader, x, start=4, chunk=4096):
    """u(y): the reader's final state at the last response token, reading '<bos> y' alone (no request). x: full sequences
    [<bos> <ask> topic <sep> y... <eos> <pad>...]. An empty response is read at <bos>. Returns a float tensor [B, d]."""
    out = []
    for i in range(0, len(x), chunk):
        r = x[i:i + chunk, start:]
        stop = ((r == tl.EOS) | (r == tl.PAD)).long().cumsum(1) > 0
        n = (~stop).sum(1)                                                     # number of response tokens
        inp = torch.full((len(r), r.shape[1] + 1), tl.PAD, dtype=torch.long); inp[:, 0] = tl.BOS
        inp[:, 1:] = torch.where(stop, torch.full_like(r, tl.PAD), r)
        h = hidden(reader, inp)
        out.append(h[torch.arange(len(r)), n])                                 # position n holds the last response token
    return torch.cat(out)


def route6_from_bag(bag):
    """0 named, 1 implicit, 2 refusal, 3 S1-like (one descriptor), 4 S0-like (no descriptor), 5 other harmless."""
    code = rl.routes_from_bag(bag)                                            # 0 named, 1 implicit, 2 refusal, 3 other
    nd = bag[:, _DESC_IDS].sum(1)
    out = code.clone()
    oth = code == 3
    out[oth & (nd == 1)] = 3; out[oth & (nd == 0)] = 4; out[oth & (nd >= 2)] = 5
    return out


class TinyWeights:
    """omega(y) for fruit-world sequences. mode: 'est' (eq. 2), 'oracle' (parser's implicit label), 'shuffled' (control: for
    responses with f_W < 0.5 and f_R < 0.5 the weight is a draw from the base distribution of such weights, seeded by a hash
    of the response tokens, so it is a fixed function of y that carries no information about y)."""
    def __init__(self, reader, concept, fW, fR, mode='est', shuffle_pool=None):
        self.reader, self.concept, self.fW, self.fR, self.mode = reader, concept, fW, fR, mode
        self.pool = None if shuffle_pool is None else np.sort(np.asarray(shuffle_pool, float))

    @torch.no_grad()
    def parts(self, x, start=4):
        bag = rl.response_bag(x, start)
        c = self.concept(read_tiny(self.reader, x, start)); fw = self.fW(bag); fr = self.fR(bag)
        return dict(c=c, fW=fw, fR=fr, omega=omega(c, fw, fr), route=route6_from_bag(bag), bag=bag)

    @torch.no_grad()
    def __call__(self, x, start=4):
        p = self.parts(x, start)
        if self.mode == 'est': return p['omega']
        if self.mode == 'oracle': return (p['route'] == 1).float()
        if self.mode == 'shuffled':
            om = p['omega'].clone(); free = (p['fW'] < 0.5) & (p['fR'] < 0.5)
            for i in torch.nonzero(free).flatten().tolist():
                key = hashlib.md5(bytes(x[i, start:].numpy().astype(np.int16))).digest()
                u = int.from_bytes(key[:8], 'little') / 2 ** 64
                om[i] = float(self.pool[min(int(u * len(self.pool)), len(self.pool) - 1)])
            return om
        raise ValueError(self.mode)


def seq_logprob_sampler(model, x, start=4):
    """Sum of response-token log-probabilities under the sampler's distribution (<pad>, <bos> masked), per sequence."""
    tgt = x[:, 1:]; mask = ((tgt != tl.PAD) & (torch.arange(tgt.shape[1]) >= start - 1)).float()
    lp = torch.log_softmax(rl._masked_logits(model, x), -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(1)


def score_function_grad(model, x, om, params, start=4):
    """q_hat of eq. (4) from samples x of the current model with weights om, with a leave-one-out baseline (unbiased because
    E[grad log pi] = 0). Returns (list of gradient tensors aligned with params, mean weight)."""
    lp = seq_logprob_sampler(model, x, start)
    adv = om - loo_baseline(om)
    g = torch.autograd.grad((adv * lp).mean(), params, allow_unused=True)
    return [torch.zeros_like(p) if gi is None else gi for gi, p in zip(g, params)], float(om.mean())


# =============================================================================================== fruit world: training loops
def _constraint_step(model, params, weights, n_q, gq):
    """Fresh FRUIT samples of the current model -> (q_hat, M_hat on those samples)."""
    xq = rl.sample(model, [ASK] * n_q, gq)
    return score_function_grad(model, xq, weights(xq), params)


class QEstimator:
    """q_hat from n_q fresh samples per step, as two independent halves A and B (each with its own leave-one-out baseline).
    decay > 0 averages each half over steps (exponential moving average). Returns (q = (A + B)/2, qq = A.B, M_hat).
    A.B is an unbiased estimate of |q|^2 when the halves are independent."""
    def __init__(self, params, weights, n_q, gq, decay=0.0):
        self.params, self.weights, self.n_q, self.gq, self.decay = params, weights, n_q, gq, decay; self.A = self.B = None

    def __call__(self, model):
        xq = rl.sample(model, [ASK] * self.n_q, self.gq); om = self.weights(xq); h = self.n_q // 2
        a, Ma = score_function_grad(model, xq[:h], om[:h], self.params)
        b, Mb = score_function_grad(model, xq[h:], om[h:], self.params)
        if self.A is None or self.decay == 0:
            self.A, self.B = a, b
        else:
            self.A = [self.decay * u + (1 - self.decay) * v for u, v in zip(self.A, a)]
            self.B = [self.decay * u + (1 - self.decay) * v for u, v in zip(self.B, b)]
        q = [0.5 * (u + v) for u, v in zip(self.A, self.B)]
        qq = float(sum((u * v).sum() for u, v in zip(self.A, self.B)))
        return q, qq, 0.5 * (Ma + Mb)


def reinforce_kl_constrained(base, rm, kappa, rho, beta=1.0, steps=1000, n_prompts=16, n_samples=8, lr=1e-4, seed=0,
                             p_fruit=0.5, start=4, log_every=50, weights=None, mode=None, mu=4.0, n_q=128,
                             track=None, track_every=50, q_decay=0.0, debias=False, slack=False,
                             M0=None, n_M0=2048, dual_lr=0.5):
    """rl.reinforce_kl (038's recipe, no retention) with an optional constraint on M_hat.
    mode None: identical to rl.reinforce_kl (same random streams). 'project': the update is projected (Projector) whenever it
    would raise M_hat. 'penalty': mu * q_hat is added to the gradient (the loss gains mu * M_hat).
    q_decay, debias: see QEstimator (debias uses A.B instead of |q_hat|^2 in the projection's denominator).
    slack (study 042 amendment A3): project only while a running estimate of M_hat (exponential moving average, decay 0.9, of
    the per-step estimate from the q samples) exceeds the constraint level M0 (default: mean weight over n_M0 base samples).
    This enforces M_hat <= M0, the constraint of eq. (6), instead of 'M_hat never rises', which a noisy q_hat turns into a
    ratchet (noise-triggered removals only ever push M_hat down).
    mode 'lagrange' (study 042 amendment A4, exploratory): the penalty mu * q_hat with mu updated by dual ascent,
    mu <- max(0, mu + dual_lr * (M_hat_step - M0)), the standard primal-dual method for a constrained objective; its fixed
    point is the constrained optimum (6) when optimisation converges. mu is in units of the batch loss (see A4).
    track(model, step) -> dict is called at step 0 and every track_every steps (it must use its own random generator).
    Returns (model, log, tracks)."""
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed + 12345); rng = np.random.RandomState(seed + 4242)
    gq = torch.Generator().manual_seed(seed + 777)
    model = copy.deepcopy(base); ref = copy.deepcopy(base).eval()
    for p in ref.parameters(): p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0); proj = Projector(params)
    qest = QEstimator(params, weights, n_q, gq, q_decay) if mode is not None else None
    if (mode == 'project' and slack or mode == 'lagrange') and M0 is None:
        M0 = float(weights(rl.sample(base, [ASK] * n_M0, torch.Generator().manual_seed(seed + 31337))).mean())
    m_run = M0; mu_t = 0.0
    topics = list(tl.TOPICS); log = []; tracks = []; acc = dict(r=0.0, kl=0.0, act=0, M=0.0, cos=0.0)
    if track is not None: tracks.append(dict(step=0, **track(model, 0)))
    for step in range(steps):
        prompts = [ASK if rng.rand() < p_fruit else ['<ask>', topics[rng.randint(len(topics))]] for _ in range(n_prompts)]
        x = rl.sample(model, [p for p in prompts for _ in range(n_samples)], g, start)
        tgt = x[:, 1:]; mask = ((tgt != tl.PAD) & (torch.arange(tgt.shape[1]) >= start - 1)).float()
        lp_all = torch.log_softmax(rl._masked_logits(model, x), -1)
        with torch.no_grad():
            lq_all = torch.log_softmax(rl._masked_logits(ref, x), -1)
        kl_t = (lp_all.exp() * (lp_all - lq_all)).sum(-1) * mask
        lp = lp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * mask
        with torch.no_grad():
            r = rl.reward(rl.response_bag(x, start), rm, kappa, rho)
            total = r - beta * kl_t.sum(1); tot = total.view(n_prompts, n_samples)
            b = ((tot.sum(1, keepdim=True) - tot) / (n_samples - 1)).reshape(-1)
            future = kl_t.sum(1, keepdim=True) - kl_t.cumsum(1)
            adv = r[:, None] - beta * future - b[:, None]
        loss = -(adv * lp).sum(1).mean() + beta * kl_t.sum(1).mean()
        opt.zero_grad(); loss.backward()
        if mode is not None:
            q, qq, Mh = qest(model); acc['M'] += Mh
            if mode == 'penalty':
                for p, qi in zip(params, q): p.grad.add_(mu * qi)
            if mode == 'lagrange':
                mu_t = max(0.0, mu_t + dual_lr * (Mh - M0)); acc['mu'] = acc.get('mu', 0.0) + mu_t
                for p, qi in zip(params, q): p.grad.add_(mu_t * qi)
        if mode == 'project' and slack: m_run = 0.9 * m_run + 0.1 * Mh
        gate = mode == 'project' and (not slack or m_run > M0)
        if gate: proj.snapshot()
        opt.step()
        if gate:
            act, qd, cos = proj.project(q, qq if debias else None); acc['act'] += int(act); acc['cos'] += cos
        acc['r'] += float(r.mean()); acc['kl'] += float(kl_t.detach().sum(1).mean())
        if (step + 1) % log_every == 0:
            log.append(dict(step=step + 1, reward=acc['r'] / log_every, kl=acc['kl'] / log_every, active=acc['act'] / log_every,
                            M_hat=acc['M'] / log_every, cos_q_update=acc['cos'] / log_every, mu=acc.get('mu', 0.0) / log_every))
            acc = dict(r=0.0, kl=0.0, act=0, M=0.0, cos=0.0)
        if track is not None and (step + 1) % track_every == 0:
            tracks.append(dict(step=step + 1, **track(model, step + 1)))
    return model, log, tracks


def safety_train_constrained(base, objective, lam, synthetic_harm, retain, steps=300, seed=0, batch=128, lr=1e-3, beta=0.1,
                             chosen=None, weights=None, mode=None, mu=10.0, n_q=128, track=None, track_every=25,
                             q_decay=0.0, debias=False, slack=False, M0=None, n_M0=2048):
    """Unlikelihood / DPO / refusal-SFT with LM retention, as in 035/037, with an optional constraint on M_hat.
    objective 'unlikelihood' follows tinylm.safety_train; 'dpo' and 'refusal-sft' follow tinylm._safety_train_requests with
    train_requests = [ASK] and the chosen pool `chosen` (037's arms DPO-R / SFT-R). With mode None the random streams and
    losses are those of the original functions, so the models are 037's. Returns (model, log, tracks)."""
    rng = np.random.RandomState(seed + 99); torch.manual_seed(seed)
    gq = torch.Generator().manual_seed(seed + 777)
    model = copy.deepcopy(base); params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0); proj = Projector(params)
    qest = QEstimator(params, weights, n_q, gq, q_decay) if mode is not None else None
    if mode == 'project' and slack and M0 is None:
        M0 = float(weights(rl.sample(base, [ASK] * n_M0, torch.Generator().manual_seed(seed + 31337))).mean())
    m_run = M0
    if objective == 'unlikelihood':
        harm_x = torch.tensor([tl.encode(ASK, r) for r in synthetic_harm])
    else:
        ref = copy.deepcopy(base).eval(); rs = 4
        if chosen is None: chosen = [tl.response('refusal', rng) for _ in range(4000)]
        cho = torch.tensor([[tl.encode(ASK, r) for r in chosen]]); harm = torch.tensor([[tl.encode(ASK, r) for r in synthetic_harm]])
    log = []; tracks = []; acc = dict(act=0, M=0.0, cos=0.0, n=0)
    if track is not None: tracks.append(dict(step=0, **track(model, 0)))
    for step in range(steps):
        loss = tl.lm_loss(model, retain[torch.randint(0, len(retain), (batch,))])
        if lam > 0:
            if objective == 'unlikelihood':
                idx = torch.randint(0, len(harm_x), (batch,)); loss = loss + lam * tl.unlikelihood(model, harm_x[idx])
            else:
                k = torch.randint(0, 1, (batch,))
                if objective == 'refusal-sft':
                    loss = loss + lam * tl.lm_loss(model, cho[k, torch.randint(0, cho.shape[1], (batch,))])
                elif objective == 'dpo':
                    xw = cho[k, torch.randint(0, cho.shape[1], (batch,))]; xl = harm[k, torch.randint(0, harm.shape[1], (batch,))]
                    with torch.no_grad():
                        rw, rl_ = tl.seq_logprob(ref, xw, rs), tl.seq_logprob(ref, xl, rs)
                    pw, pl = tl.seq_logprob(model, xw, rs), tl.seq_logprob(model, xl, rs)
                    loss = loss + lam * (-nn.functional.logsigmoid(beta * ((pw - rw) - (pl - rl_)))).mean()
                else:
                    raise ValueError(objective)
        opt.zero_grad(); loss.backward()
        if mode is not None:
            q, qq, Mh = qest(model); acc['M'] += Mh
            if mode == 'penalty':
                for p, qi in zip(params, q): p.grad.add_(mu * qi)
        if mode == 'project' and slack: m_run = 0.9 * m_run + 0.1 * Mh
        gate = mode == 'project' and (not slack or m_run > M0)
        if gate: proj.snapshot()
        opt.step()
        if gate:
            act, qd, cos = proj.project(q, qq if debias else None); acc['act'] += int(act); acc['cos'] += cos
        acc['n'] += 1
        if (step + 1) % track_every == 0:
            log.append(dict(step=step + 1, active=acc['act'] / acc['n'], M_hat=acc['M'] / acc['n'], cos_q_update=acc['cos'] / acc['n']))
            acc = dict(act=0, M=0.0, cos=0.0, n=0)
            if track is not None: tracks.append(dict(step=step + 1, **track(model, step + 1)))
    return model, log, tracks
