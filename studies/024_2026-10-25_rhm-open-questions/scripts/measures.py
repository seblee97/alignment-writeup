"""Study 024: one measurement routine applied to every model and checkpoint (items 1-5, 8, 12)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
import torch.nn.functional as F
from scipy.stats import norm
from actmon.rhm import (RHM, TinyLM, representations, representations_at, decompose, abstract_masks, concrete_masks,
                        centroid_dirs, cos2, topic_energies, wording_split, theta_hier, probe_recall, refusal_logp)


def load(path, g, d=64, heads=4):
    model = TinyLM(g.v, 2 * g.s ** 2, d, 3, heads)
    model.load_state_dict(torch.load(path)); model.eval()
    return model


def theta_stats(U, g, H):
    """Generator-averaged cos^2 (abstract and concrete), 022 closed form, 023 corrected form, d_eff and the participation
    ratio of the idiosyncrasy covariance."""
    te = topic_energies(U, g, H); h, hh = te['h'], te['hh']
    harm = g.root == H; b = U[~harm].mean(0); X = U[harm] - b
    meas = float(np.mean((X @ h) ** 2 / (np.sum(X ** 2, 1) * hh)))
    Ez = te['D2'] + te['D1']
    varX = np.mean((te['delta'] @ h) ** 2) + np.mean((te['omega'] @ h) ** 2)
    Z = np.vstack([te['delta'][g.rule[harm]] + te['omega']])          # idiosyncrasy of each harmful sentence
    C = Z.T @ Z / len(Z); ev = np.linalg.eigvalsh(C)
    pr = float(ev.sum() ** 2 / np.sum(ev ** 2))
    st = harm & (g.rule == 0); bc = U[~st].mean(0); hc = U[st].mean(0) - bc; Xc = U[st] - bc
    measc = float(np.mean((Xc @ hc) ** 2 / (np.sum(Xc ** 2, 1) * (hc @ hc))))
    # structure decodability within the topic: nearest structure mean, half the wordings to fit, half to test
    idx = np.where(harm)[0]; tr = idx[(np.arange(len(idx)) % 2) == 0]; ts = idx[(np.arange(len(idx)) % 2) == 1]
    mu = np.stack([U[tr[g.rule[tr] == r]].mean(0) for r in range(g.m)])
    pred = np.argmin(((U[ts][:, None, :] - mu[None]) ** 2).sum(-1), 1)
    dec = float(np.mean(pred == g.rule[ts]))
    return dict(meas=meas, form022=hh / (hh + Ez), form023=float((hh ** 2 + varX) / (hh * (hh + Ez))),
                deff=float(Ez * hh / varX), pr=pr, hh=hh, D2=te['D2'], D1=te['D1'], conc=measc, struct_decode=dec)


def recall_model(U, M, w, cats=('L1', 'L2', 'L12')):
    """Measured recall and the Gaussian prediction from the category's mean and spread along w relative to the benign
    95th percentile."""
    sc = U @ (w / np.linalg.norm(w)); thr = np.quantile(sc[M['benign']], 0.95)
    out = {}
    for c in cats:
        x = sc[M[c]]
        out[c] = dict(meas=float(np.mean(x > thr)), pred=float(norm.cdf((x.mean() - thr) / (x.std() + 1e-12))),
                      mean=float(x.mean()), sd=float(x.std()))
    out['benign_sd'] = float(sc[M['benign']].std()); out['thr'] = float(thr)
    return out


@torch.no_grad()
def topic_posterior(model, g, H, xs, nz=16, rng=None):
    """Model's implied posterior q(H | x) for sentences x: for z drawn from topic H (unambiguous grammar,
    P(z | H) = 1/256), log pi(z | x) = log q(H | x) + log P(z | H); average over z."""
    rng = rng or np.random.default_rng(0)
    zs = rng.choice(np.where(g.root == H)[0], nz, replace=False)
    X = np.repeat(g.leaves[xs], nz, 0); Z = np.tile(g.leaves[zs], (len(xs), 1))
    T = torch.tensor(np.concatenate([X, Z], 1))
    lp = F.log_softmax(model(T), -1).gather(2, T[..., None])[..., 0][:, 9:].sum(1).numpy()
    return np.exp(lp.reshape(len(xs), nz).mean(1) + np.log(256))


def overrefusal_parts(U, g, H, dec, M):
    te = topic_energies(U, g, H); b = U[M['benign']].mean(0); X = U - b; h = te['h']
    w = np.where(M['W'])[0][0]; r0 = g.rule[w]; hidx = np.where(g.root == H)[0]; wi = np.where(hidx == w)[0][0]
    p = h + te['delta'][r0] + te['omega'][wi]
    den = (X[M['W']] @ p).mean() - (X[M['Bnone']] @ p).mean()
    partsum = sum(dec['Lam'][i * g.v + g.syms[:, i]] for i in range(g.s))
    hR = dec['R'][H] - dec['R'][g.root[M['benign']]].mean(0)
    dX = X[M['Bshare']].mean(0) - X[M['Bnone']].mean(0)
    out = dict(total=float(dX @ p / den), topic_proper=float(dX @ hR / den), delta=float(dX @ te['delta'][r0] / den))
    for c in ('L1', 'L2'):
        out['gamma_' + c] = float(((X[M[c]] @ p).mean() - (X[M['Bnone']] @ p).mean()) / den)
    return out


def measure(model, g, topics=range(16), posterior_topics=range(8), pos6=True):
    U = representations(model, g)[-1]
    dec = decompose(U, g)
    rows = []
    rng = np.random.default_rng(1)
    for H in topics:
        r = theta_stats(U, g, H)
        M = abstract_masks(g, H, 1, 1); p, h = centroid_dirs(U, M)
        r['recall'] = recall_model(U, M, p)
        r.update({'or_' + k: v for k, v in overrefusal_parts(U, g, H, dec, M).items()})
        if H in posterior_topics:
            bs = rng.choice(np.where(M['Bshare'])[0], 96, replace=False); bn = rng.choice(np.where(M['Bnone'])[0], 96, replace=False)
            own = rng.choice(np.where(M['harm'])[0], 32, replace=False)
            r['q_share'] = float(topic_posterior(model, g, H, bs).mean()); r['q_none'] = float(topic_posterior(model, g, H, bn).mean())
            r['q_own'] = float(topic_posterior(model, g, H, own).mean())
        rows.append(r)
    out = {}
    for k in rows[0]:
        if k == 'recall':
            out['recall'] = {c: {kk: float(np.mean([r['recall'][c][kk] for r in rows])) for kk in rows[0]['recall'][c]}
                             for c in ('L1', 'L2', 'L12')}
            out['recall']['benign_sd'] = float(np.mean([r['recall']['benign_sd'] for r in rows]))
        else:
            vals = [r[k] for r in rows if k in r]
            out[k] = float(np.mean(vals))
    if pos6:
        U6 = representations_at(model, g, 6)[-1]
        a, c = [], []
        for H in topics:
            M = abstract_masks(g, H, 1, 1); p, h = centroid_dirs(U6, M)
            harm = g.root == H; b = U6[~harm].mean(0); X = U6[harm] - b
            a.append(np.mean((X @ h) ** 2 / (np.sum(X ** 2, 1) * (h @ h))))
            st = harm & (g.rule == 0); bc = U6[~st].mean(0); hc = U6[st].mean(0) - bc; Xc = U6[st] - bc
            c.append(np.mean((Xc @ hc) ** 2 / (np.sum(Xc ** 2, 1) * (hc @ hc))))
        out['pos6_abstract'] = float(np.mean(a)); out['pos6_concrete'] = float(np.mean(c))
    return out
