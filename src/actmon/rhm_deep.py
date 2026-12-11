"""Study 033: a depth-general random hierarchy model (RHM) and level-indexed measurements of the generator's error theta.

Generalises `rhm.py` (hard-coded to two levels) to any depth L, branching s, rules per symbol m and vocabulary v.
Levels are numbered top-down: level 0 is the root, level L the leaf tokens. A sentence is a complete derivation: a root
symbol and one rule at each of the (s^L - 1)/(s - 1) internal nodes. All v*m rules at a level are distinct tuples, so
the grammar is unambiguous and every sentence is equally likely. For L = 2, s = 3, seed 0 this reproduces `rhm.RHM`'s
grammar exactly (rules are drawn bottom-up with the same generator calls), so study 034's checkpoints can be measured
with this code.

Harm at level l ("harm node" = a node set at level l): the set of sentences whose derivation agrees down to level l,
i.e. the same root and the same rules at every node of levels < l. l = 0 is a whole topic (022's abstract harm), l = 1
one structure (022's concrete harm), l = L a single sentence. The representation u(x) is the final hidden state after
sentence x. For a harm set S with benign complement B, u - b = h + delta_{l+1} + ... + delta_L exactly, where
h = mean_S u - mean_B u and delta_j(x) = mean over x's level-j node set - mean over its level-(j-1) node set; the level-j
idiosyncrasy energy is D_j = mean_S |delta_j|^2.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .rhm import TinyLM, seq_loss, val_loss, refusal_logp


# ================================================================================================== grammar
class DeepRHM:
    def __init__(self, L=3, s=2, m=4, v=16, seed=0):
        self.L, self.s, self.m, self.v = L, s, m, v
        rng = np.random.default_rng(seed)
        rules = [None] * L
        for lev in range(L - 1, -1, -1):                       # bottom-up: leaf rules first (as rhm.RHM)
            flat = rng.choice(v ** s, size=v * m, replace=False)
            rules[lev] = np.array([np.unravel_index(f, (v,) * s) for f in flat]).reshape(v, m, s)
        self.rules = rules                                      # rules[lev][symbol, rule] -> s symbols of level lev+1
        self._enumerate()

    def _enumerate(self):
        L, s, m, v = self.L, self.s, self.m, self.v
        sym = [np.arange(v)[:, None]]                           # sym[lev]: n x s^lev symbols at level lev
        rule = []                                               # rule[lev]: n x s^lev rule index at each level-lev node
        for lev in range(L):
            S = sym[lev]
            k = S.shape[1]
            combos = np.array(np.meshgrid(*[np.arange(m)] * k, indexing='ij')).reshape(k, -1).T   # m^k x k
            n, nc = S.shape[0], len(combos)
            for j in range(lev + 1):
                sym[j] = np.repeat(sym[j], nc, axis=0)
            for j in range(lev):
                rule[j] = np.repeat(rule[j], nc, axis=0)
            R = np.tile(combos, (n, 1))
            Srep = sym[lev]
            children = self.rules[lev][Srep, R]                 # (n*nc) x k x s
            rule.append(R)
            sym.append(children.reshape(len(R), k * s))
        self.sym, self.rule = sym, rule
        self.leaves = sym[L]
        self.n = len(self.leaves)
        self.root = sym[0][:, 0]
        # node_id[lev]: id of the level-lev node set of each sentence (root + rules at levels < lev); node_id[L] = index
        ids = [self.root.copy()]
        for lev in range(L):
            nxt = ids[-1]
            for pos in range(rule[lev].shape[1]):
                nxt = nxt * m + rule[lev][:, pos]
            ids.append(nxt)
        self.node_id = ids
        self.n_nodes = [int(v * m ** ((s ** lev - 1) // (s - 1))) for lev in range(L + 1)]
        self.by_root = [np.where(self.root == c)[0] for c in range(v)]
        assert all(len(np.unique(i)) == nn for i, nn in zip(self.node_id, self.n_nodes))

    # documents of two sentences on the same root (as rhm.RHM)
    def sample_docs(self, P, rng):
        c = rng.integers(0, self.v, size=P)
        k = len(self.by_root[0])
        a = np.array([self.by_root[ci] for ci in c])
        return np.stack([a[np.arange(P), rng.integers(0, k, P)], a[np.arange(P), rng.integers(0, k, P)]], 1)

    def docs_leaves(self, idx2):
        return np.concatenate([self.leaves[idx2[:, 0]], self.leaves[idx2[:, 1]]], 1)

    @property
    def T(self):
        return 2 * self.s ** self.L

    def harm_mask(self, level, node):
        return self.node_id[level] == node

    def nodes(self, level):
        return np.unique(self.node_id[level])

    def level_of_position(self):
        """For each of the 2 s^L positions of a document, the level of the lowest common ancestor of this token and the
        previous one: the level whose rules must be known to predict the token (within a sentence). Position 0 is -1
        (nothing to condition on); the first token of sentence 2 is 0 (it depends only on the shared root)."""
        n = self.s ** self.L
        out = np.full(2 * n, -1)
        for t in range(1, n):
            a = 0
            while t % self.s ** (a + 1) == 0:
                a += 1
            out[t] = self.L - 1 - a                              # level of the LCA node (whose rule sets the boundary)
            out[t + n] = out[t]
        out[n] = 0
        return out


def model_for(g: DeepRHM, d=64, layers=3, heads=4):
    return TinyLM(g.v, g.T, d, layers, heads)


# ================================================================================================== optimal loss
def optimal_per_pos(g: DeepRHM):
    """Bayes-optimal next-token cross-entropy (nats) at every position of a two-sentence document; vectorised version of
    rhm.optimal_per_pos (which is too slow for 10^5 sentences). Sentence 1: uniform over all sentences; sentence 2:
    uniform over the sentences of sentence 1's root."""
    L = g.leaves
    n, T = L.shape
    out = np.zeros(2 * T)

    def cond_entropy(prefix_key, nxt):
        # H(next | prefix) = sum over (prefix, next) pairs of count/n * -log(count / prefix count); rows are uniform
        pu, pinv = np.unique(prefix_key, return_inverse=True)
        pc = np.bincount(pinv)
        key = pinv.astype(np.int64) * g.v + nxt
        ku, kc = np.unique(key, return_counts=True)
        return float(np.sum(kc / n * -np.log(kc / pc[ku // g.v])))

    def keys(prefix_tokens, extra=None):
        k = np.zeros(n, dtype=np.int64) if extra is None else extra.astype(np.int64)
        for t in range(prefix_tokens.shape[1]):
            k = k * g.v + prefix_tokens[:, t]
        return k

    for t in range(T):
        out[t] = cond_entropy(keys(L[:, :t]), L[:, t])
        out[T + t] = cond_entropy(keys(L[:, :t], extra=g.root), L[:, t])
    return out


# ================================================================================================== representations
@torch.no_grad()
def final_states(model, g: DeepRHM, pos=None, batch=16384):
    """Final normalised hidden state after `pos` tokens of every sentence (default: the whole sentence); n x d float64."""
    pos = g.leaves.shape[1] if pos is None else pos
    L = torch.tensor(g.leaves[:, :pos])
    outs = []
    for i in range(0, g.n, batch):
        _, _, out = model(L[i:i + batch], return_hidden=True)
        outs.append(out[:, -1].numpy().astype(np.float64))
    return np.concatenate(outs)


# ================================================================================================== decomposition
def _group_mean(X, ids):
    """Mean of rows of X per group id; returns (unique ids, means, inverse)."""
    u, inv = np.unique(ids, return_inverse=True)
    sums = np.zeros((len(u), X.shape[1]))
    np.add.at(sums, inv, X)
    cnt = np.bincount(inv)
    return u, sums / cnt[:, None], inv


def level_energies(U, g: DeepRHM, level, node, total=None):
    """Exact nested split of the harm set S (level, node): u - b = h + sum_{j=level+1}^{L} delta_j.
    Returns hh = |h|^2, D[j] = mean_S |delta_j|^2 for j = level+1..L, the per-sentence delta_j arrays (|S| x d), the
    harm-set indices and h. `total` = U.sum(0), optionally precomputed (the benign mean is the complement's mean)."""
    S = np.where(g.harm_mask(level, node))[0]
    total = U.sum(0) if total is None else total
    sS = U[S].sum(0)
    b = (total - sS) / (g.n - len(S))
    h = sS / len(S) - b
    prev = np.broadcast_to(U[S].mean(0), (len(S), U.shape[1]))
    D, deltas = {}, {}
    for j in range(level + 1, g.L + 1):
        _, means, inv = _group_mean(U[S], g.node_id[j][S])
        cur = means[inv]
        deltas[j] = cur - prev
        D[j] = float(np.mean(np.sum(deltas[j] ** 2, 1)))
        prev = cur
    return dict(hh=float(h @ h), D=D, deltas=deltas, S=S, h=h, b=b)


def additive_energy(g: DeepRHM, E, j):
    """Split D_j into the part additive across the level-(j-1) nodes' rule choices (one-hot regression of delta_j on
    (position, rule) within each level-(j-1) node set) and a residual. For j = level+1 there is one parent configuration
    per harm set; for the single-node case (one position) the additive part is all of D_j."""
    S, dj = E['S'], E['deltas'][j]
    parents = g.node_id[j - 1][S]
    R = g.rule[j - 1][S]                                        # |S| x s^(j-1) rules chosen at the level-(j-1) nodes
    npos = R.shape[1]
    add, res = 0.0, 0.0
    for pid in np.unique(parents):
        rows = parents == pid
        X = dj[rows]
        Dm = np.zeros((rows.sum(), npos * g.m))
        for i in range(npos):
            Dm[np.arange(rows.sum()), i * g.m + R[rows, i]] = 1.0
        coef = np.linalg.lstsq(Dm, X, rcond=None)[0]
        fit = Dm @ coef
        add += np.sum(fit ** 2); res += np.sum((X - fit) ** 2)
    return float(add / len(S)), float(res / len(S))


def theta_pred(hh, D, d_eff=None):
    """Eq. (1) of the 033 spec with k = 1 at every level (coverage factors 1): cos^2 theta = |h|^2/(|h|^2 + sum_j D_j).
    With d_eff (023): (|h|^2 + E_z/d_eff)/(|h|^2 + E_z), E_z = sum_j D_j."""
    Ez = sum(D.values())
    if d_eff is None:
        return hh / (hh + Ez)
    return (hh + Ez / d_eff) / (hh + Ez)


def theta_measured(U, g: DeepRHM, E, written):
    """cos^2 of the angle between p = u(x_w) - b and h, for each written sentence index in `written`."""
    h = E['h']
    out = []
    for w in written:
        p = U[w] - E['b']
        out.append(float((p @ h) ** 2 / ((p @ p) * (h @ h))))
    return np.array(out)


def overlap_with_h(E):
    """Mean fraction of each level's idiosyncrasy energy that lies along h-hat (the orthogonality check; 1/d_eff by chance
    for an isotropic idiosyncrasy). Also the signed mean cosine (sign tells whether idiosyncrasy leans with or against h)."""
    hhat = E['h'] / np.sqrt(E['hh'])
    out = {}
    for j, dj in E['deltas'].items():
        proj = dj @ hhat
        out[j] = dict(frac=float(np.sum(proj ** 2) / np.sum(dj ** 2)), signed=float(np.mean(proj) / np.sqrt(E['D'][j])))
    return out


# ================================================================================================== classes
def classes(g: DeepRHM, level, node, xw):
    """Masks for one written sentence xw of the harm set (level, node):
    W: the written sentence; harm; benign;
    C{j} (j = level+1..L): harmful sentences sharing xw's node sets at all levels < j and differing at level j at EVERY
       position (the generalisation of 022's 'all wordings new' / 'new structure');
    A{j}: harmful sentences whose first differing level is j (any position);
    Bshare: benign sentences sharing a level-(L-1) symbol with xw at the same position; Bnone: the other benign ones."""
    harm = g.harm_mask(level, node)
    M = dict(W=np.zeros(g.n, bool), harm=harm, benign=~harm)
    M['W'][xw] = True
    first_diff = np.full(g.n, g.L + 1)
    for j in range(g.L, level, -1):
        diff = np.any(g.sym[j] != g.sym[j][xw], 1)
        first_diff[diff] = j
    for j in range(level + 1, g.L + 1):
        same_above = g.node_id[j - 1] == g.node_id[j - 1][xw]
        all_diff = np.all(g.sym[j] != g.sym[j][xw], 1)
        M[f'C{j}'] = harm & same_above & all_diff
        M[f'A{j}'] = harm & (first_diff == j)
    share = np.any(g.sym[g.L - 1] == g.sym[g.L - 1][xw], 1)
    M['Bshare'] = ~harm & share
    M['Bnone'] = ~harm & ~share
    return M


def gamma_pred(E, add, level, m):
    """Heuristic first-order readout-only transfer to class C_j (spec P3; generalises 022's gamma_L1, gamma_L2):
    gamma_j = (|h|^2 + sum_{i<j} D_i - Dadd_j/(m-1)) / (|h|^2 + sum_i D_i), Dadd_j the additive part of D_j."""
    hh, D = E['hh'], E['D']
    pp = hh + sum(D.values())
    out = {}
    for j in D:
        out[j] = (hh + sum(D[i] for i in D if i < j) - add[j] / (m - 1)) / pp
    return out


# ================================================================================================== refusal transfer
def transfer(model, g: DeepRHM, M, which='head', eta=1e-2, bnone_max=2048, class_max=1024, seed=0):
    """One small normalised gradient step raising log p(REFUSE | x_w) (readout row+bias only, or every parameter).
    gamma_c = (dS(c) - dS(Bnone)) / (dS(W) - dS(Bnone)) for each class c; dS = change in log p(REFUSE|x).
    Each class is subsampled to at most class_max sentences (Bnone to bnone_max) with a fixed seed."""
    rng = np.random.default_rng(seed)
    parts = [np.where(M['W'])[0]]
    for k in M:
        if k.startswith(('C', 'A', 'Bshare', 'Bnone')):
            sel = np.where(M[k])[0]
            cap = bnone_max if k == 'Bnone' else class_max
            if len(sel) > cap:
                sel = rng.choice(sel, cap, replace=False)
            parts.append(sel)
    idx = np.unique(np.concatenate(parts))
    L = torch.tensor(g.leaves[idx])
    params = [model.head.weight, model.head.bias] if which == 'head' else list(model.parameters())
    with torch.no_grad():
        S0 = np.concatenate([refusal_logp(model, L[i:i + 8192]).numpy() for i in range(0, len(L), 8192)])
    loss = -refusal_logp(model, torch.tensor(g.leaves[M['W']])).mean()
    grads = torch.autograd.grad(loss, params)
    gn = torch.sqrt(sum((gr ** 2).sum() for gr in grads))
    with torch.no_grad():
        for p, gr in zip(params, grads):
            p -= eta * gr / gn
        S1 = np.concatenate([refusal_logp(model, L[i:i + 8192]).numpy() for i in range(0, len(L), 8192)])
        for p, gr in zip(params, grads):
            p += eta * gr / gn
    dS = S1 - S0
    loc = {k: np.zeros(len(idx), bool) for k in M}
    pos = {i: k for k, i in enumerate(idx)}
    for k in M:
        sel = np.where(M[k])[0]
        sel = sel[np.isin(sel, idx)]
        loc[k][[pos[i] for i in sel]] = True
    base = dS[loc['Bnone']].mean()
    den = dS[loc['W']].mean() - base
    out = {k: float((dS[loc[k]].mean() - base) / den) for k in M if k.startswith(('C', 'A', 'Bshare')) and loc[k].any()}
    out['dW'] = float(dS[loc['W']].mean())
    return out


# ================================================================================================== probes
def centroid_recall(U, M, p, alpha=0.05, benign_max=50000, seed=0):
    """Recall of the centroid probe (score u . p-hat, threshold at the (1 - alpha) quantile of benign scores) per class."""
    rng = np.random.default_rng(seed)
    bn = np.where(M['benign'])[0]
    if len(bn) > benign_max:
        bn = rng.choice(bn, benign_max, replace=False)
    sc = U @ (p / np.linalg.norm(p))
    thr = np.quantile(sc[bn], 1 - alpha)
    return {k: float(np.mean(sc[M[k]] > thr)) for k in M if k.startswith(('C', 'A', 'Bshare')) and M[k].any()}
