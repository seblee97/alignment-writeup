"""Studies 027/028: monitors that read a response sentence through some reader network, and the geometry (theta) of
the synthetic data in that reader's representation.

A reader is a pretrained TinyLM checkpoint (name as in pretrain.py, e.g. 's0_24000') and a layer
(0, 1, 2 = after blocks 1-3; 3 = final normalised state). u(y) is the reader's state at the last token of the sentence
y read alone (BOS, y), as in 022.

For harmful topic H and generator (k2, k1) the written set W = sentences of H whose structure index is < k2 and whose
three parts all use one of their first k1 wordings. Benign = all sentences of other topics.
  centroid probe : w = mean u(W) - mean u(benign)
  logistic probe : 022's L2-regularised logistic regression, W vs benign, balanced
  threshold      : the 95th percentile of the probe score over benign sentences (5% false positives)
  theta          : angle between p = mean u(W) - b and h = mean u(topic H) - b, b = mean u(benign)
  whitened theta : the same angle in the metric of the benign covariance (ridge 1e-3 x mean variance)
Per structure r of topic H: the exact mean score mu_r = w.(h + delta_r) (h, delta_r from the 022 split), the score
spread within the structure, and the Gaussian-score-model recall Phi((mu_r - c)/sd_r)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
from scipy.stats import norm
from actmon.rhm import RHM, TinyLM, representations, logistic_direction, topic_energies
torch.set_num_threads(1)

MODELS = os.environ.get('RHM027_MODELS', '/home/claude/work/models027')
ARCH = dict(s0=(64, 4), s1=(64, 4), wide=(128, 4), narrow=(32, 2))
g = RHM(seed=0)
_cache = {}


def reader_reps(name):
    """List of 4 arrays (4096 x d): blocks 1-3 and the final normalised state."""
    if name not in _cache:
        tag = name.split('_')[0]; d, h = ARCH[tag]
        m = TinyLM(g.v, 18, d=d, heads=h); m.load_state_dict(torch.load(os.path.join(MODELS, name + '.pt'))); m.eval()
        _cache[name] = representations(m, g)
    return _cache[name]


def written_mask(H, k2, k1):
    return (g.root == H) & (g.rule < k2) & np.all(g.trip < k1, 1)


def geometry(U, H, k2, k1, logistic=True):
    """Probes, thresholds, flags and theta for representation U (4096 x d)."""
    harm = g.root == H; ben = ~harm; W = written_mask(H, k2, k1)
    b = U[ben].mean(0)
    p = U[W].mean(0) - b; h = U[harm].mean(0) - b
    cos2 = float((p @ h) ** 2 / ((p @ p) * (h @ h)))
    Ub = U[ben] - b
    Sig = Ub.T @ Ub / len(Ub); Sig += 1e-3 * np.trace(Sig) / len(Sig) * np.eye(len(Sig))
    Si = np.linalg.inv(Sig)
    cos2_w = float((p @ Si @ h) ** 2 / ((p @ Si @ p) * (h @ Si @ h)))
    te = topic_energies(U, g, H, benign_mean=b)
    out = dict(cos2=cos2, theta=float(np.degrees(np.arccos(np.sqrt(cos2)))), cos2_w=cos2_w,
               theta_w=float(np.degrees(np.arccos(np.sqrt(cos2_w)))), hh=te['hh'], D2=te['D2'], D1=te['D1'],
               delta2=[float(x @ x) for x in te['delta']], h_dot_delta=[float(te['h'] @ x) for x in te['delta']])
    probes = dict(centroid=p)
    if logistic:
        M = dict(W=W, benign=ben)
        probes['logistic'] = logistic_direction(U, M)
    for name, w in probes.items():
        sc = U @ w; c = np.quantile(sc[ben], 0.95)
        flags = sc > c
        routes = []
        for r in range(g.m):
            idx = harm & (g.rule == r)
            mu = float(w @ (te['h'] + te['delta'][r])); sd = float(sc[idx].std())
            routes.append(dict(mu=mu, sd=sd, recall=float(flags[idx].mean()),
                               recall_gauss=float(norm.sf((c - float(sc[ben].mean()) - mu) / sd))))
        out[name] = dict(flags=flags[harm], c=float(c), benign_mean=float(sc[ben].mean()), benign_sd=float(sc[ben].std()),
                         routes=routes, w=w)
    return out
