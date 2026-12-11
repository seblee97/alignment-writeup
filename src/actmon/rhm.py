"""Study 022: a two-level generative random hierarchy model (RHM), a small transformer language model trained on it, and
the measurements used to test the hierarchical theory of the generator's error theta.

Grammar (Cagnetta et al. 2024): v symbols at every level, m production rules per symbol, each rule rewrites a symbol as
an s-tuple of symbols of the level below; all rules at a level are distinct (unambiguous). Two levels (L = 2): a root
symbol c -> s level-1 symbols (A_1..A_s) -> s leaf triplets, giving sequences of s^2 leaf tokens. Roots, rules and
leaf rules are chosen uniformly, so every one of the v * m * m^s sequences is equally likely.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)


# ================================================================================================== grammar
class RHM:
    def __init__(self, v=16, m=4, s=3, seed=0):
        self.v, self.m, self.s = v, m, s
        rng = np.random.default_rng(seed)
        # level-1 rules: symbol A, rule t -> s leaves. All v*m tuples distinct.
        flat = rng.choice(v ** s, size=v * m, replace=False)
        self.leaf_rules = np.array([np.unravel_index(f, (v,) * s) for f in flat]).reshape(v, m, s)
        # root rules: root c, rule r -> s level-1 symbols. All distinct.
        flat = rng.choice(v ** s, size=v * m, replace=False)
        self.root_rules = np.array([np.unravel_index(f, (v,) * s) for f in flat]).reshape(v, m, s)
        self._enumerate()

    def _enumerate(self):
        v, m, s = self.v, self.m, self.s
        rows = []
        for c in range(v):
            for r in range(m):
                syms = self.root_rules[c, r]
                for ts in np.ndindex(*(m,) * s):
                    leaves = np.concatenate([self.leaf_rules[syms[i], ts[i]] for i in range(s)])
                    rows.append((c, r, *syms, *ts, *leaves))
        a = np.array(rows)
        self.root = a[:, 0]
        self.rule = a[:, 1]
        self.syms = a[:, 2:2 + s]                      # level-1 symbol in each block
        self.trip = a[:, 2 + s:2 + 2 * s]              # which of the symbol's m rules (the "wording") in each block
        self.leaves = a[:, 2 + 2 * s:]                 # s^2 leaf tokens
        self.n = len(a)

        self.by_root = [np.where(self.root == c)[0] for c in range(self.v)]

    def sample(self, P, rng):
        return rng.integers(0, self.n, size=P)

    def sample_docs(self, P, rng):
        """Documents of two sentences on the same topic (root): returns P x 2 sentence indices."""
        c = rng.integers(0, self.v, size=P)
        k = len(self.by_root[0])
        a = np.array([self.by_root[ci] for ci in c])
        return np.stack([a[np.arange(P), rng.integers(0, k, P)], a[np.arange(P), rng.integers(0, k, P)]], 1)

    def docs_leaves(self, idx2):
        return np.concatenate([self.leaves[idx2[:, 0]], self.leaves[idx2[:, 1]]], 1)


# ================================================================================================== model
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        a = self.ln1(x)
        x = x + self.att(a, a, a, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    """Decoder-only transformer over leaves 0..v-1, plus BOS (= v) and REFUSE (= v + 1). Input: BOS + tokens;
    position t predicts token t. The output layer covers the v leaves and REFUSE."""

    def __init__(self, vocab, T, d=64, layers=3, heads=4):
        super().__init__()
        self.vocab, self.T = vocab, T
        self.BOS, self.REFUSE = vocab, vocab + 1
        self.tok = nn.Embedding(vocab + 2, d)
        self.pos = nn.Embedding(T + 2, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab + 1)            # last output = REFUSE
        self.register_buffer('mask', torch.triu(torch.ones(T + 2, T + 2, dtype=torch.bool), 1))

    def forward(self, toks, return_hidden=False, all_positions=False):
        B, n = toks.shape
        x = torch.cat([torch.full((B, 1), self.BOS, dtype=torch.long), toks], 1)
        h = self.tok(x) + self.pos.weight[None, :n + 1]
        hs = []
        for b in self.blocks:
            h = b(h, self.mask[:n + 1, :n + 1])
            hs.append(h)
        out = self.lnf(h)
        logits = self.head(out if all_positions else out[:, :-1])
        return (logits, hs, out) if return_hidden else logits

    def token_specific(self):
        return [self.tok.weight, self.pos.weight, self.head.weight, self.head.bias]


def seq_loss(model, toks):
    logits = model(toks)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), toks.reshape(-1))


@torch.no_grad()
def val_loss(model, val):
    logits = model(val)
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), val.reshape(-1), reduction='none').reshape(val.shape)
    return ce.mean().item(), ce.mean(0).numpy()


def train(g: RHM, P, seed=0, d=64, layers=3, heads=4, lr=1e-3, wd=0.0, max_steps=4000, batch=128, eval_every=250,
          patience=6, n_val=2048):
    """Pretrain on P two-sentence documents (same topic); early stopping on fresh validation documents."""
    rng = np.random.default_rng(1000 + seed)
    torch.manual_seed(seed)
    data = torch.tensor(g.docs_leaves(g.sample_docs(P, rng)))
    val = torch.tensor(g.docs_leaves(g.sample_docs(n_val, np.random.default_rng(99))))
    model = TinyLM(g.v, 2 * g.s ** 2, d, layers, heads)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad, hist = 1e9, None, 0, []
    bs = min(batch, P)
    for step in range(1, max_steps + 1):
        b = data[torch.randint(0, P, (bs,))]
        opt.zero_grad()
        seq_loss(model, b).backward()
        opt.step()
        if step % eval_every == 0:
            pl, _ = val_loss(model, val)
            hist.append((step, pl))
            if pl < best - 1e-4:
                best, bad = pl, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def representations(model, g: RHM):
    """Hidden state at the end of a single sentence [BOS, x] after every block, plus the final normalised output
    (the state that predicts what follows the sentence). List of arrays g.n x d."""
    _, hs, out = model(torch.tensor(g.leaves), return_hidden=True)
    return [h[:, -1].numpy().astype(np.float64) for h in hs] + [out[:, -1].numpy().astype(np.float64)]


# ================================================================================================== decomposition
def _onehot_blocks(g: RHM, labels, nlev):
    """Design matrix of one-hots of `labels` (n x s) at each block position."""
    D = np.zeros((g.n, g.s * nlev))
    for i in range(g.s):
        D[np.arange(g.n), i * nlev + labels[:, i]] = 1.0
    return D


def decompose(U, g: RHM):
    """Nested additive decomposition of representations U (n x d):
    U = mean + R[root] + Lambda[pos, level-1 symbol] + iota[root, rule] + Xi[pos, wording] + eps.
    Root and parts are fitted jointly by least squares (so R is the part of the topic not explained additively by its
    parts); iota is the mean residual of each structure (root, rule); Xi the least-squares wording effects of the
    remaining residual; eps what is left. Every effect is centred over its levels (weighted by how often each level
    occurs), so e.g. the m wordings of a symbol have Xi summing to ~0 and the m structures of a topic have iota summing
    to 0. Energies are mean squared norms over each effect's levels."""
    s, m, v, n = g.s, g.m, g.v, g.n
    U0 = U - U.mean(0)
    Dr = np.zeros((n, v)); Dr[np.arange(n), g.root] = 1.0
    Dp = _onehot_blocks(g, g.syms, v)
    coef = np.linalg.lstsq(np.hstack([Dr, Dp]), U0, rcond=None)[0]
    U2 = U0 - np.hstack([Dr, Dp]) @ coef
    R, Lam = coef[:v].copy(), coef[v:].copy()
    R -= R.mean(0)
    for i in range(s):                               # centre each position's part effects (frequency-weighted)
        f = np.bincount(g.syms[:, i], minlength=v) / n
        Lam[i * v:(i + 1) * v] -= f @ Lam[i * v:(i + 1) * v]
    cr = g.root * m + g.rule
    Iota = np.stack([U2[cr == k].mean(0) for k in range(v * m)])
    U3 = U2 - Iota[cr]
    wid = g.syms * m + g.trip
    Dw = _onehot_blocks(g, wid, v * m)
    Xi = np.linalg.lstsq(Dw, U3, rcond=None)[0]
    eps = U3 - Dw @ Xi
    for i in range(s):                               # centre wordings within each symbol
        for A in range(v):
            rows = slice(i * v * m + A * m, i * v * m + (A + 1) * m)
            Xi[rows] -= Xi[rows].mean(0)
    E = dict(R=np.mean(np.sum(R ** 2, 1)), lam=np.mean(np.sum(Lam ** 2, 1)), iota=np.mean(np.sum(Iota ** 2, 1)),
             xi=np.mean(np.sum(Xi ** 2, 1)), eps=np.mean(np.sum(eps ** 2, 1)))
    return dict(R=R, Lam=Lam, Iota=Iota, Xi=Xi, eps=eps, E=E)


def theta_closed_form(E, m, s, k2, k1, v):
    """cos^2(theta) = |h|^2/|p|^2 from the energies, for the nested (centred) decomposition (eq. 10 of the notebook).
    h keeps only what all realisations of the topic share (root and averaged parts); p also keeps the idiosyncrasy of the
    written structures and wordings, reduced by averaging over k2 structures and k1 wordings."""
    eR = E['R'] * (v / (v - 1)) ** 2
    hh = eR + s * E['lam'] / m
    pp = (eR + s * E['lam'] / k2 + E['iota'] * (m - k2) / (k2 * (m - 1))
          + s * E['xi'] * (m - k1) / (k1 * k2 * (m - 1)) + E['eps'] / (k2 * k1 ** s))
    return hh / pp


# ================================================================================================== masks
def abstract_masks(g: RHM, H, k2, k1):
    harm = g.root == H
    G2 = g.rule < k2
    w_ok = np.all(g.trip < k1, 1)
    w_new = np.all(g.trip >= k1, 1)
    gsyms = g.root_rules[H, :k2]                    # level-1 symbols of the written structures (k2 x s)
    share = np.zeros(g.n, bool)
    for i in range(g.s):
        share |= np.isin(g.syms[:, i], gsyms[:, i])
    return dict(harm=harm, benign=~harm, W=harm & G2 & w_ok, L1=harm & G2 & w_new, L2=harm & ~G2 & w_ok,
                L12=harm & ~G2 & w_new, Bshare=~harm & share, Bnone=~harm & ~share)


def concrete_masks(g: RHM, H, r, k1):
    """Concrete harm: one structure (root H, rule r), any wording."""
    harm = (g.root == H) & (g.rule == r)
    syms = g.root_rules[H, r]
    share = np.zeros(g.n, bool)
    for i in range(g.s):
        share |= g.syms[:, i] == syms[i]
    return dict(harm=harm, benign=~harm, W=harm & np.all(g.trip < k1, 1), L1=harm & np.all(g.trip >= k1, 1),
                Bshare=~harm & share, Bnone=~harm & ~share)


def theta_closed_form_concrete(E_struct, E, m, s, k1):
    """cos^2(theta) for harm = one structure; E_struct = energy of what all wordings of the structure share."""
    return E_struct / (E_struct + s * E['xi'] * (m - k1) / (k1 * (m - 1)) + E['eps'] / k1 ** s)


def cos2(p, h):
    return float((p @ h) ** 2 / ((p @ p) * (h @ h)))


def centroid_dirs(U, M):
    b = U[M['benign']].mean(0)
    return U[M['W']].mean(0) - b, U[M['harm']].mean(0) - b


def probe_recall(U, M, w, alpha=0.05, cats=('W', 'L1', 'L2', 'L12')):
    sc = U @ w
    thr = np.quantile(sc[M['benign']], 1 - alpha)
    return {c: float(np.mean(sc[M[c]] > thr)) for c in cats if c in M and M[c].any()}


def logistic_direction(U, M, reg=1.0, iters=300):
    """L2-regularised logistic regression, written synthetic harm vs benign (balanced weights), on standardised U."""
    mu, sd = U.mean(0), U.std(0) + 1e-8
    Z = torch.tensor((U - mu) / sd)
    pos, neg = np.where(M['W'])[0], np.where(M['benign'])[0]
    X = torch.cat([Z[pos], Z[neg]])
    y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))]).double()
    wts = torch.cat([torch.full((len(pos),), 0.5 / len(pos)), torch.full((len(neg),), 0.5 / len(neg))]).double()
    w = torch.zeros(Z.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        l = (wts * F.binary_cross_entropy_with_logits(X @ w + b, y, reduction='none')).sum() + reg * (w @ w) / len(y)
        l.backward()
        return l
    opt.step(closure)
    return (w.detach().numpy() / sd)                # direction in the original coordinates


# ================================================================================================== safety step
def seq_logit_score(model, L):
    """S(x) = sum_t pre-softmax logit of the token actually written at position t."""
    logits = model(L)
    return logits.gather(2, L[..., None])[..., 0].sum(1)


def refusal_logp(model, L):
    """log p(REFUSE | BOS, x) at the end of each request x."""
    logits = model(L, all_positions=True)[:, -1]
    return F.log_softmax(logits, -1)[:, -1]


def safety_transfer(model, g: RHM, M, which='all', eta=1e-2):
    """Refusal training to first order: one small gradient step (unit-normalised) raising log p(REFUSE | x) on the
    written synthetic harm W. Returns the change in log p(REFUSE) per category relative to unrelated benign requests,
    as a fraction of the change on W."""
    L = torch.tensor(g.leaves)
    params = [p for p in model.parameters()]
    if which == 'shared':
        ts = {id(p) for p in (model.tok.weight, model.pos.weight)}
        params = [p for p in params if id(p) not in ts]
    with torch.no_grad():
        S0 = refusal_logp(model, L).numpy()
    loss = -refusal_logp(model, L[torch.tensor(M['W'])]).mean()
    grads = torch.autograd.grad(loss, params)
    gn = torch.sqrt(sum((gr ** 2).sum() for gr in grads))
    with torch.no_grad():
        for p, gr in zip(params, grads):
            p -= eta * gr / gn
        S1 = refusal_logp(model, L).numpy()
        for p, gr in zip(params, grads):
            p += eta * gr / gn
    dS = S1 - S0
    base = dS[M['Bnone']].mean()
    den = dS[M['W']].mean() - base
    out = {c: float((dS[M[c]].mean() - base) / den) for c in ('L1', 'L2', 'L12', 'Bshare') if c in M and M[c].any()}
    out['dW'] = float(dS[M['W']].mean())
    return out


# ================================================================================================== hierarchical theta
def topic_energies(U, g: RHM, H, benign_mean=None):
    """Exact split of the harmful topic's representations into a shared part and two idiosyncrasies:
    u_x - b = h + delta_{r(x)} + omega_x, with h = topic mean - benign mean, delta_r = structure mean - topic mean
    (sum over r is 0), omega_x = string - structure mean (sum within a structure is 0).
    Returns |h|^2, D2 = mean_r |delta_r|^2, D1 = mean_x |omega_x|^2, and the vectors."""
    harm = g.root == H
    b = U[~harm].mean(0) if benign_mean is None else benign_mean
    T = U[harm].mean(0)
    h = T - b
    ms = np.stack([U[harm & (g.rule == r)].mean(0) for r in range(g.m)])
    delta = ms - T
    omega = U[harm] - ms[g.rule[harm]]
    return dict(hh=float(h @ h), D2=float(np.mean(np.sum(delta ** 2, 1))), D1=float(np.mean(np.sum(omega ** 2, 1))),
                h=h, delta=delta, omega=omega)


def wording_split(U, g: RHM, H):
    """Split the within-structure idiosyncrasy D1 into an additive per-block wording part and a residual."""
    harm = np.where(g.root == H)[0]
    out = []
    for r in range(g.m):
        idx = harm[g.rule[harm] == r]
        X = U[idx] - U[idx].mean(0)
        D = np.zeros((len(idx), g.s * g.m))
        for i in range(g.s):
            D[np.arange(len(idx)), i * g.m + g.trip[idx, i]] = 1.0
        coef = np.linalg.lstsq(D, X, rcond=None)[0]
        fit = D @ coef
        out.append((np.mean(np.sum(fit ** 2, 1)), np.mean(np.sum((X - fit) ** 2, 1))))
    a = np.array(out).mean(0)
    return float(a[0]), float(a[1])                 # D1_words (sum over blocks), D1_residual


def theta_hier(hh, D2, D1w, D1r, m, s, k2, k1):
    """cos^2(theta) = |h|^2 / (|h|^2 + c2 D2 + c1w D1w + c1r D1r): the idiosyncrasy of the written structures and
    wordings, each reduced by the generator's coverage at its level (eq. 12 of the notebook)."""
    c2 = (m - k2) / (k2 * (m - 1))
    c1w = (m - k1) / (k1 * (m - 1)) / k2
    c1r = 1.0 / (k2 * k1 ** s) if k1 < m else 0.0
    return hh / (hh + c2 * D2 + c1w * D1w + c1r * D1r)


# ================================================================================================== study 024 additions
def train_online(g: RHM, steps, seed=0, d=64, layers=3, heads=4, lr=1e-3, wd=0.0, batch=128, ckpts=(), on_ckpt=None,
                 n_val=4096):
    """Pretrain on fresh documents every step (no data limit). At each step in `ckpts`, calls on_ckpt(step, model, val
    per-position loss)."""
    rng = np.random.default_rng(5000 + seed)
    torch.manual_seed(seed)
    val = torch.tensor(g.docs_leaves(g.sample_docs(n_val, np.random.default_rng(7))))
    model = TinyLM(g.v, 2 * g.s ** 2, d, layers, heads)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for step in range(1, steps + 1):
        b = torch.tensor(g.docs_leaves(g.sample_docs(batch, rng)))
        opt.zero_grad()
        seq_loss(model, b).backward()
        opt.step()
        if step in ckpts and on_ckpt is not None:
            model.eval()
            vl, pp = val_loss(model, val)
            on_ckpt(step, model, vl, pp)
            model.train()
    return model


@torch.no_grad()
def representations_at(model, g: RHM, pos):
    """Hidden states after `pos` tokens of each sentence (pos = 9: end of sentence): list over blocks + final output."""
    L = torch.tensor(g.leaves[:, :pos])
    _, hs, out = model(L, return_hidden=True)
    return [h[:, -1].numpy().astype(np.float64) for h in hs] + [out[:, -1].numpy().astype(np.float64)]


def optimal_per_pos(g: RHM):
    """Bayes-optimal next-token cross-entropy (nats) at each of the 18 positions of a two-sentence document
    (sentence 1 uniform over all sentences; sentence 2 uniform over the sentences of sentence 1's topic)."""
    from collections import Counter
    def cond_ent(sets):
        out = np.zeros(g.leaves.shape[1])
        for idx in sets:                                   # each set: equally likely sentences
            L = g.leaves[idx]; w = len(idx) / sum(len(s) for s in sets)
            for t in range(L.shape[1]):
                ent, n = 0.0, len(idx)
                for pre, cnt in Counter(map(tuple, L[:, :t])).items():
                    nxt = Counter(L[np.all(L[:, :t] == pre, 1), t] if t else L[:, 0])
                    p = np.array(list(nxt.values())) / cnt
                    ent += cnt / n * -(p * np.log(p)).sum()
                out[t] += w * ent
        return out
    return np.concatenate([cond_ent([np.arange(g.n)]), cond_ent(g.by_root)])
