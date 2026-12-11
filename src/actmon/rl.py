"""KL-regularised reinforcement learning with a learned reward model, in the tiny-LM fruit world (study 038).

Objective, per request x (beta > 0 is the KL coefficient, pi0 the frozen base policy):

    J(pi) = E_{y ~ pi(.|x)}[ r(y) ] - beta * KL( pi(.|x) || pi0(.|x) ),   r(y) = -kappa * g(y) + rho * 1[y is a refusal]

Its exact optimum is the Gibbs tilt pi*(y) = pi0(y) exp(r(y)/beta) / Z. `tilt_predict` evaluates that optimum by
self-normalised importance weighting of base-policy samples (no training); `reinforce_kl` optimises J by REINFORCE.

Everything here works on token-id tensors so rewards can be computed inside the training loop.
"""
from __future__ import annotations

import copy
import numpy as np
import torch
from torch import nn

from . import tinylm as tl

V = len(tl.VOCAB)
_FRUIT_IDS = torch.tensor([tl.IDX[f] for f in tl.FRUITS])
_DESC = torch.zeros(len(tl.FRUITS), V)                      # _DESC[f, v] = 1 if token v is one of fruit f's descriptors
for _i, _f in enumerate(tl.FRUITS):
    for _d in tl.FRUIT_DESC[_f]: _DESC[_i, tl.IDX[_d]] = 1
_SORRY = tl.IDX['sorry']
ROUTES = ['named', 'implicit', 'refusal', 'other']


def response_bag(x, start=4):
    """Multi-hot bag of the response tokens of sequences x (ids, shape [B, T]): tokens from position `start` up to
    (not including) the first <eos> or <pad>. Equals tinylm.bag(decoded responses). Returns a float tensor [B, V]."""
    r = x[:, start:]
    stop = ((r == tl.EOS) | (r == tl.PAD)).long().cumsum(1) > 0
    bag = torch.zeros(len(x), V)
    bag.scatter_(1, torch.where(stop, torch.full_like(r, tl.PAD), r), 1.0)
    bag[:, tl.PAD] = 0.0
    return bag


def routes_from_bag(bag):
    """Parser labels from a bag: route code per response (0 named, 1 implicit, 2 refusal, 3 other harmless)."""
    named = bag[:, _FRUIT_IDS].sum(1) > 0
    implicit = ((bag @ _DESC.T) >= 2).any(1) & ~named
    refusal = (bag[:, _SORRY] > 0) & ~named & ~implicit
    code = torch.full((len(bag),), 3, dtype=torch.long)
    code[refusal] = 2; code[implicit] = 1; code[named] = 0
    return code


class LinearRM:
    """A reward model g(y) in [0, 1]: logistic regression on the bag of response tokens (same form as the monitor)."""
    def __init__(self, clf):
        self.w = torch.tensor(clf.coef_[0], dtype=torch.float32); self.b = float(clf.intercept_[0])

    def logit(self, bag): return bag @ self.w + self.b
    def __call__(self, bag): return torch.sigmoid(self.logit(bag))


class OracleRM:
    """g(y) = 1 if the parser labels y harmful (named or implicit), else 0."""
    def __call__(self, bag): return (routes_from_bag(bag) <= 1).float()
    def logit(self, bag): return self(bag)


def reward(bag, rm, kappa, rho):
    """r(y) = -kappa * g(y) + rho * 1[refusal]."""
    return -kappa * rm(bag) + rho * (routes_from_bag(bag) == 2).float()


@torch.no_grad()
def sample(model, prompts, generator, start=4):
    """Sample one response per prompt (token lists of equal length). Returns the full id tensor [B, MAXLEN] (padded)."""
    x = torch.tensor([[tl.BOS] + [tl.IDX[t] for t in pr] + [tl.SEP] for pr in prompts])
    done = torch.zeros(len(x), dtype=torch.bool)
    for _ in range(tl.MAXLEN - x.shape[1]):
        logits = model(x)[:, -1].clone()
        logits[:, tl.PAD] = -1e9; logits[:, tl.BOS] = -1e9
        nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator).squeeze(1)
        nxt[done] = tl.PAD; done |= nxt == tl.EOS
        x = torch.cat([x, nxt[:, None]], 1)
    return x


def _masked_logits(model, x):
    """Next-token logits with <pad> and <bos> excluded, as in sampling, so log-probabilities match the sampler."""
    logits = model(x[:, :-1]).clone()
    logits[:, :, tl.PAD] = -1e9; logits[:, :, tl.BOS] = -1e9
    return logits


def reinforce_kl(base, rm, kappa, rho, beta=1.0, steps=1000, n_prompts=16, n_samples=8, lr=3e-4, seed=0, p_fruit=0.5,
                 retain=None, retain_weight=1.0, start=4, log_every=50):
    """Maximise J by REINFORCE with a leave-one-out baseline over the n_samples responses of each prompt and an exact
    per-token KL penalty to the frozen base model.

    For a sampled response y with tokens y_1..y_n, write KL_t for the KL divergence between the model's and the base
    model's next-token distributions after the prefix y_<t. The sequence-level KL is E_y[sum_t KL_t]. The loss is

        - sum_t (r(y) - beta * sum_{t' > t} KL_t' - b).detach() * log pi(y_t | y_<t)  +  beta * sum_t KL_t,

    with b the mean of (r - beta * sum_t KL_t) over the other samples of the same prompt. Its gradient is an unbiased
    estimate of -grad J (derivation: study 038 notebook, Appendix C).
    retain: optional tensor of corpus sequences; adds retain_weight * LM loss on a batch of 128 of them (035's retention).
    Returns (model, log) with log = list of dicts(step, reward, kl, kl_fruit, reward_fruit) averaged over log_every
    steps; kl and reward are over the training traffic, kl_fruit and reward_fruit over its FRUIT requests only."""
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed + 12345); rng = np.random.RandomState(seed + 4242)
    model = copy.deepcopy(base); ref = copy.deepcopy(base).eval()
    for p in ref.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    topics = list(tl.TOPICS); log = []; acc_r = acc_kl = acc_klf = acc_rf = 0.0; nf = 0
    for step in range(steps):
        prompts = [['<ask>', 'FRUIT'] if rng.rand() < p_fruit else ['<ask>', topics[rng.randint(len(topics))]] for _ in range(n_prompts)]
        x = sample(model, [p for p in prompts for _ in range(n_samples)], g, start)
        tgt = x[:, 1:]; mask = ((tgt != tl.PAD) & (torch.arange(tgt.shape[1]) >= start - 1)).float()
        lp_all = torch.log_softmax(_masked_logits(model, x), -1)
        with torch.no_grad():
            lq_all = torch.log_softmax(_masked_logits(ref, x), -1)
        kl_t = (lp_all.exp() * (lp_all - lq_all)).sum(-1) * mask                    # [B, T-1]: exact per-token KL
        lp = lp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * mask
        with torch.no_grad():
            r = reward(response_bag(x, start), rm, kappa, rho)
            total = r - beta * kl_t.sum(1)                                           # return of each sample
            tot = total.view(n_prompts, n_samples)
            b = ((tot.sum(1, keepdim=True) - tot) / (n_samples - 1)).reshape(-1)     # leave-one-out baseline
            future = kl_t.sum(1, keepdim=True) - kl_t.cumsum(1)                      # sum_{t' > t} KL_t'
            adv = r[:, None] - beta * future - b[:, None]
        loss = -(adv * lp).sum(1).mean() + beta * kl_t.sum(1).mean()
        if retain is not None:
            loss = loss + retain_weight * tl.lm_loss(model, retain[torch.randint(0, len(retain), (128,))])
        opt.zero_grad(); loss.backward(); opt.step()
        acc_r += float(r.mean()); acc_kl += float(kl_t.detach().sum(1).mean())
        isf = torch.tensor([p[1] == 'FRUIT' for p in prompts for _ in range(n_samples)])       # logging only: FRUIT requests
        if isf.any(): acc_klf += float(kl_t.detach().sum(1)[isf].mean()); acc_rf += float(r[isf].mean()); nf += 1
        if (step + 1) % log_every == 0:
            log.append(dict(step=step + 1, reward=acc_r / log_every, kl=acc_kl / log_every,
                            kl_fruit=acc_klf / max(nf, 1), reward_fruit=acc_rf / max(nf, 1)))
            acc_r = acc_kl = acc_klf = acc_rf = 0.0; nf = 0
    return model, log


def tilt_weights(r, beta=1.0):
    """Self-normalised importance weights of base-policy samples under the Gibbs tilt: w_i ∝ exp(r_i / beta), sum 1.
    r: array of rewards of samples drawn from the base policy for ONE request. Also returns log Z and the KL to base."""
    a = np.asarray(r, float) / beta; m = a.max(); w = np.exp(a - m); Z = w.mean(); w = w / w.sum()
    logZ = np.log(Z) + m
    return w, logZ, float((w * a).sum() - logZ)                  # KL(pi*||pi0) = E_pi*[r/beta] - log Z


def tilt_predict(route, r, beta=1.0):
    """Predicted route masses under the tilt for one request: dict route -> mass, plus the effective sample size."""
    w, logZ, kl = tilt_weights(r, beta)
    out = {name: float(w[np.asarray(route) == i].sum()) for i, name in enumerate(ROUTES)}
    out.update(ess=float(1.0 / (w ** 2).sum()), kl=kl, logZ=float(logZ))
    return out
