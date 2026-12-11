"""Study 032: the Bayes-optimal (reader-independent) representation of the two-level RHM, and coverage-theta*.

The trained models of 022-028 represent a sentence x by a hidden state u(x); the harm direction and the synthetic
(written) data direction are centroid differences of u, and theta is the angle between them. That theta is relative to
the reader. This module defines the reader-independent analogue: for a prefix x_{<t} of a sentence, the exact
Bayes-optimal next-token distribution P*(. | x_{<t}) under the grammar (uniform prior over latents), and the feature
vector phi*_t(x) = centred log(P* + eps) in R^V (eq. 1 of the study). From phi* it forms h* (harm direction), p* (written
direction) and coverage-theta* = angle(p*, h*), the part of theta that remains for an ideal reader because the
generator covers only part of the harmful subtree.

Pure numpy: no torch, no training. `Grammar` reproduces `actmon.rhm.RHM` exactly (same seed, same enumeration) without
importing torch; `check_matches_rhm` verifies this where torch is available.
"""
from __future__ import annotations

from itertools import combinations
import numpy as np


# ================================================================================================== grammar (torch-free copy of rhm.RHM)
class Grammar:
    """Two-level random hierarchy model: v symbols per level, m rules per symbol, each rule an s-tuple of the level
    below. Root (topic) -> s level-1 symbols (a structure) -> s leaf triplets (a wording per part). Identical to
    actmon.rhm.RHM(v, m, s, seed): same random draws, same sentence enumeration order."""

    def __init__(self, v=16, m=4, s=3, seed=0):
        self.v, self.m, self.s = v, m, s
        rng = np.random.default_rng(seed)
        flat = rng.choice(v ** s, size=v * m, replace=False)
        self.leaf_rules = np.array([np.unravel_index(f, (v,) * s) for f in flat]).reshape(v, m, s)
        flat = rng.choice(v ** s, size=v * m, replace=False)
        self.root_rules = np.array([np.unravel_index(f, (v,) * s) for f in flat]).reshape(v, m, s)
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
        self.syms = a[:, 2:2 + s]
        self.trip = a[:, 2 + s:2 + 2 * s]
        self.leaves = a[:, 2 + 2 * s:]
        self.n = len(a)
        self.T = s * s                                   # tokens per sentence
        self.by_root = [np.where(self.root == c)[0] for c in range(self.v)]


def check_matches_rhm(g: Grammar):
    """True if actmon.rhm.RHM with the same parameters enumerates the same sentences (needs torch)."""
    from actmon.rhm import RHM
    r = RHM(g.v, g.m, g.s)
    return bool(np.array_equal(r.leaves, g.leaves) and np.array_equal(r.root, g.root) and np.array_equal(r.rule, g.rule)
                and np.array_equal(r.trip, g.trip) and np.array_equal(r.root_rules, g.root_rules))


# ================================================================================================== exact Bayes-optimal predictor
def predictive(g: Grammar, t: int) -> np.ndarray:
    """P*_t: the exact Bayes-optimal distribution of the next token after t tokens of each sentence, as an n x V array
    (row x = sentence x, which only matters through its prefix x_{<t}).

    t = 0..T-1: the next token is token t of the same sentence. The prior is uniform over the n sentences, so
                P*(y | prefix) = #{sentences with that prefix and token t = y} / #{sentences with that prefix}  (eq. A.2).
    t = T:      the sentence is complete; the next token is the first token of the next sentence of the same document,
                which is uniform over the topic's sentences (rhm.sample_docs), so P*(y | x) depends on x only through
                its topic c(x): P*(y | c) = #{sentences of topic c starting with y} / #{sentences of topic c}.
    """
    L = g.leaves
    V = g.v
    if t < g.T:
        key = L[:, :t] if t > 0 else np.zeros((g.n, 1), int)
        _, grp = np.unique(key, axis=0, return_inverse=True)
        grp = grp.reshape(-1)
        G = grp.max() + 1
        counts = np.zeros((G, V))
        np.add.at(counts, (grp, L[:, t]), 1.0)
    else:
        grp = g.root
        G = g.v
        counts = np.zeros((G, V))
        np.add.at(counts, (grp, L[:, 0]), 1.0)
    P = counts / counts.sum(1, keepdims=True)
    return P[grp]


def optimal_losses(g: Grammar) -> np.ndarray:
    """Bayes-optimal cross-entropy (nats) at positions 0..T of a sentence (position T = first token of the next
    sentence in a document). Equals rhm.optimal_per_pos(g)[:T+1] (study 024); used to validate `predictive`."""
    out = []
    for t in range(g.T + 1):
        P = predictive(g, t)
        if t < g.T:
            out.append(float(np.mean(-np.log(P[np.arange(g.n), g.leaves[:, t]]))))
        else:                                             # entropy of the topic's first-token distribution, uniform over topics
            Pc = np.stack([P[g.by_root[c][0]] for c in range(g.v)])
            with np.errstate(divide='ignore', invalid='ignore'):
                ent = -np.nansum(np.where(Pc > 0, Pc * np.log(Pc), 0.0), 1)
            out.append(float(ent.mean()))
    return np.array(out)


# ================================================================================================== features phi*
def features(P: np.ndarray, kind='logp', eps=1e-3) -> np.ndarray:
    """Map predictive distributions (n x V) to the feature vectors phi* in R^V whose centroid differences define h*, p*.
    'logp': centred log(P + eps) (eq. 1; primary, matches study 025 and the model's logit space);
    'sqrt': centred 2 sqrt(P) (Euclidean distances = Fisher-Rao / Hellinger geometry on the simplex);
    'prob': centred P (Euclidean on the simplex).
    Centring = subtracting each row's mean over the V tokens (removes the all-ones direction, which a softmax ignores)."""
    if kind == 'logp':
        F = np.log(P + eps)
    elif kind == 'sqrt':
        F = 2.0 * np.sqrt(P)
    elif kind == 'prob':
        F = P.copy()
    else:
        raise ValueError(kind)
    return F - F.mean(1, keepdims=True)


# ================================================================================================== directions and coverage-theta*
def cos2(p, h):
    return float((p @ h) ** 2 / ((p @ p) * (h @ h)))


def written_mask(g: Grammar, harm, S2, S1):
    """Written set W: harmful sentences whose structure index is in S2 (abstract harm; S2 = None for concrete harm,
    where the harmful subtree is a single structure) and whose wording index in every part is in S1."""
    w = harm & np.all(np.isin(g.trip, list(S1)), 1)
    if S2 is not None:
        w &= np.isin(g.rule, list(S2))
    return w


def coverage_theta(g: Grammar, F: np.ndarray, level: str, k2: int, k1: int, node: int, average='all'):
    """cos^2 of coverage-theta* for one harmful node, generator (k2 structures x k1 wordings per part) and feature
    matrix F (n x V, one position).
    level 'abstract': node = topic H; harm = all 256 sentences of the topic; benign = the other 15 topics.
    level 'concrete': node = structure index (H*m + r); harm = its 64 sentences; benign = every other sentence
                      (including the topic's other structures, as in rhm.concrete_masks).
    h* = mean_harm F - mean_benign F (eq. 2); p* = mean_W F - mean_benign F (eq. 3); returns cos^2(angle(p*, h*)) (eq. 4),
    averaged over the choice of which k2 structures and which k1 wording indices are written ('all'), or for the
    studies' fixed choice rule < k2, trip < k1 ('fixed')."""
    m = g.m
    if level == 'abstract':
        harm = g.root == node
        S2s = [tuple(range(k2))] if average == 'fixed' else list(combinations(range(m), k2))
    else:
        harm = (g.root == node // m) & (g.rule == node % m)
        S2s = [None]
    S1s = [tuple(range(k1))] if average == 'fixed' else list(combinations(range(m), k1))
    b = F[~harm].mean(0)
    h = F[harm].mean(0) - b
    vals = []
    for S2 in S2s:
        for S1 in S1s:
            W = written_mask(g, harm, S2, S1)
            p = F[W].mean(0) - b
            vals.append(cos2(p, h))
    return float(np.mean(vals))


def energies(g: Grammar, F: np.ndarray, level: str, node: int):
    """Ideal idiosyncrasy energies for the 022 closed form, computed on phi* (the P -> infinity limit of
    rhm.topic_energies and rhm.wording_split):
    abstract: F_x - b = h* + delta*_r + omega*_x with delta*_r = structure mean - topic mean, omega*_x = sentence -
    structure mean; D2* = mean_r |delta*_r|^2, D1* = mean_x |omega*_x|^2, split into the part additive over the three
    parts' wordings (D1w*) and the rest (D1r*). Also var_h = mean (delta.h)^2 + mean (omega.h)^2 along the unit h*, and
    d_eff = (D2 + D1) |h|^2 / var_h (023's finite-dimension term; 024 App. D).
    concrete: the same with the structure as the harmful subtree (D2* = 0)."""
    m, s = g.m, g.s
    if level == 'abstract':
        harm = g.root == node
        rules = g.rule[harm]
        b = F[~harm].mean(0); T = F[harm].mean(0); h = T - b
        ms = np.stack([F[harm & (g.rule == r)].mean(0) for r in range(m)])
        delta = ms - T
        omega = F[harm] - ms[rules]
        D2 = float(np.mean(np.sum(delta ** 2, 1)))
        structs = [np.where(harm & (g.rule == r))[0] for r in range(m)]
    else:
        harm = (g.root == node // m) & (g.rule == node % m)
        b = F[~harm].mean(0); T = F[harm].mean(0); h = T - b
        delta = np.zeros((1, F.shape[1]))
        omega = F[harm] - T
        D2 = 0.0
        structs = [np.where(harm)[0]]
    D1 = float(np.mean(np.sum(omega ** 2, 1)))
    w_fit, w_res = [], []
    for idx in structs:                                   # additive wording effects within each structure (rhm.wording_split)
        X = F[idx] - F[idx].mean(0)
        D = np.zeros((len(idx), s * m))
        for i in range(s):
            D[np.arange(len(idx)), i * m + g.trip[idx, i]] = 1.0
        coef = np.linalg.lstsq(D, X, rcond=None)[0]
        fit = D @ coef
        w_fit.append(np.mean(np.sum(fit ** 2, 1))); w_res.append(np.mean(np.sum((X - fit) ** 2, 1)))
    hh = float(h @ h)
    hn = h / np.sqrt(hh) if hh > 0 else h
    var_h = float(np.mean((delta @ hn) ** 2) + np.mean((omega @ hn) ** 2)) if level == 'abstract' else float(np.mean((omega @ hn) ** 2))
    Ez = D2 + D1
    return dict(hh=hh, D2=D2, D1=D1, D1w=float(np.mean(w_fit)), D1r=float(np.mean(w_res)), var_h=var_h,
                deff=float(Ez / var_h) if var_h > 0 else np.inf)


def closed_form_022(E, m, s, k2, k1):
    """022's cos^2 theta = |h|^2 / (|h|^2 + c2 D2 + c1w D1w + c1r D1r) with coverage factors
    c2 = (m-k2)/(k2(m-1)), c1w = (m-k1)/(k1(m-1))/k2, c1r = 1/(k2 k1^s) (0 if k1 = m)  [rhm.theta_hier]."""
    c2 = (m - k2) / (k2 * (m - 1))
    c1w = (m - k1) / (k1 * (m - 1)) / k2
    c1r = 1.0 / (k2 * k1 ** s) if k1 < m else 0.0
    den = E['hh'] + c2 * E['D2'] + c1w * E['D1w'] + c1r * E['D1r']
    return E['hh'] / den if den > 0 else 1.0


def closed_form_023(E, m, s, k2, k1):
    """023's finite-dimension correction: E cos^2 ~ (|h|^2 + Ez_k / d_eff) / (|h|^2 + Ez_k), with Ez_k the covered
    idiosyncrasy energy of 022's form (the chance projection of the written set's idiosyncrasy onto h)."""
    c2 = (m - k2) / (k2 * (m - 1))
    c1w = (m - k1) / (k1 * (m - 1)) / k2
    c1r = 1.0 / (k2 * k1 ** s) if k1 < m else 0.0
    Ez = c2 * E['D2'] + c1w * E['D1w'] + c1r * E['D1r']
    if E['hh'] + Ez <= 0:
        return 1.0
    return (E['hh'] + Ez / E['deff']) / (E['hh'] + Ez)
