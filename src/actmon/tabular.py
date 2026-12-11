"""Study 029: a tabular (lookup-table) response policy with the same unlikelihood safety training as the transformer.

The policy over responses y = (y_1..y_9) given a request x is a product of per-context softmaxes,
    pi(y | x) = prod_t softmax(z[c_t])[y_t],   c_t = (x, y_<t),
one free logit vector z[c] per context c, initialised from a transformer's per-position log-probabilities so that the
tabular policy starts *exactly* at the transformer's distribution over the grammatical responses (plus one "other"
bucket per context holding the ungrammatical mass). Safety training is gradient descent on the written mass
    L_safe(x) = log sum_{y in W} pi(y | x).
Because every context has its own logits, nothing learned in one context can transfer to another: this is the
no-generalisation baseline against which the transformer's behaviour is compared (029 App. A).

Gradient (029 eq. A.3): dL/dz[c, k] = q_{c,k} - q_c p_{c,k}, with q_c the share of W's mass (under pi) that passes
through context c and q_{c,k} the share that passes through c and then emits token k."""
from __future__ import annotations
import numpy as np


class TabularPolicy:
    def __init__(self, leaves: np.ndarray, lp: np.ndarray):
        """leaves: (n, T) token ids of the grammatical responses; lp: (n, T) per-position log-probabilities of those
        responses under the initial model for ONE request. Builds the context tree as flat arrays."""
        n, T = leaves.shape
        self.n, self.T = n, T
        ctx_id = {}; tokens = []                                     # tokens[c] = {tok: (slot, logp)}
        ctx_of = np.zeros((n, T), int); slot_of = np.zeros((n, T), int)
        for t in range(T):
            for i in range(n):
                key = tuple(leaves[i, :t])
                if key not in ctx_id:
                    ctx_id[key] = len(ctx_id); tokens.append({})
                c = ctx_id[key]; ctx_of[i, t] = c; tok = int(leaves[i, t])
                if tok not in tokens[c]:
                    tokens[c][tok] = (len(tokens[c]), float(lp[i, t]))
                slot_of[i, t] = tokens[c][tok][0]
        C = len(ctx_id)
        sizes = np.array([len(tokens[c]) + 1 for c in range(C)])       # +1: the 'other' bucket
        self.off = np.concatenate([[0], np.cumsum(sizes)[:-1]]); self.sizes = sizes
        z = np.zeros(sizes.sum())
        for c in range(C):
            lps = np.array([v[1] for v in sorted(tokens[c].values())])
            other = max(1.0 - np.exp(lps).sum(), 1e-6)
            z[self.off[c]:self.off[c] + sizes[c]] = np.concatenate([lps, [np.log(other)]])
        self.z = z
        self.flat = (self.off[ctx_of] + slot_of)                        # (n, T) index into z of each emitted token
        self.ctx_flat = np.repeat(np.arange(C), sizes)                 # context of each slot
        self.C = C

    def _logsoftmax(self):
        z = self.z
        mx = np.maximum.reduceat(z, self.off)
        e = np.exp(z - mx[self.ctx_flat])
        lse = np.log(np.add.reduceat(e, self.off)) + mx
        return z - lse[self.ctx_flat]

    def logp_pos(self):
        """Per-position log-probabilities log p(y_t | x, y_<t) of every grammatical response: (n, T)."""
        return self._logsoftmax()[self.flat]

    def logp(self):
        return self.logp_pos().sum(1)

    def step(self, Wmask: np.ndarray, eta: float):
        """One gradient-descent step on L = log sum_{y in W} pi(y | x). Returns the loss before the step."""
        lsm = self._logsoftmax(); lp = lsm[self.flat].sum(1)
        piW = np.exp(lp[Wmask]); mass = piW.sum()
        share = piW / mass                                              # q_y
        q = np.zeros_like(self.z)                                       # q_{c,k}: W share through context c emitting k
        np.add.at(q, self.flat[Wmask].ravel(), np.repeat(share, self.T))
        qc = np.add.reduceat(q, self.off)                               # q_c
        p = np.exp(lsm)
        self.z = self.z - eta * (q - qc[self.ctx_flat] * p)             # eq. A.3
        return float(np.log(mass))


def run_tabular(leaves, lp_all, Wmask, harm, eta=0.05, target=0.2, wtarget=0.01, max_steps=2000, every=1):
    """Train one TabularPolicy per request (lp_all: (B, n, T)) by gradient descent until the mean harmful mass over the
    requests <= target x its start, or the written mass <= wtarget x its start (in the tabular model total harm need not
    fall, because mass leaving W is displaced to other responses and nothing generalises). Returns (trajectory of the request-mean pi over harmful responses (steps x |harm|),
    initial per-position log-probs (B, n, T), final per-position log-probs, number of steps)."""
    pols = [TabularPolicy(leaves, lp_all[b]) for b in range(lp_all.shape[0])]
    traj = []
    lp0 = np.stack([p.logp_pos() for p in pols])
    for step in range(max_steps + 1):
        lps = np.stack([p.logp_pos() for p in pols]); P = np.exp(lps[:, harm].sum(2))
        if step % every == 0:
            traj.append(P.mean(0))
        PW = P[:, Wmask[harm]].sum(1).mean()
        if step == 0: H0 = P.sum(1).mean(); W0 = PW
        if P.sum(1).mean() <= target * H0 or PW <= wtarget * W0:
            break
        for p in pols: p.step(Wmask, eta)
    return np.stack(traj), lp0, lps, step
