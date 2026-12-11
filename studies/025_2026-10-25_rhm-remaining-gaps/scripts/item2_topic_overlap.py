"""Study 025, item 2: topic directions overlap because the Bayes-optimal next-token distributions after the sentence
overlap. (a) Correlate cos(h_c, h_c') with the cosine of the centred optimal log-probabilities of sentence 2's first
token (grammar only), and with shared-part counts. (b) Split dual-use over-refusal along p into the route through each
benign sentence's topic identity (sentence replaced by its topic mean) and predict that route from the grammar:
measured norms with grammar cosines, and a pure-grammar value for a fully trained model (p = h, equal norms):
    OR_opt = (mean_{B-share} G(c,H) - mean_{B-none} G(c,H)) / (1 - mean_{B-none} G(c,H)),  G = cosine of centred log q."""
import sys, os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, representations, abstract_masks

g = RHM(seed=0); v = g.v; iu = np.triu_indices(v, 1)
q = np.stack([np.bincount(g.leaves[g.by_root[c], 0], minlength=v) / len(g.by_root[c]) for c in range(v)])
def cosm(X):
    X = X - X.mean(0); n = X / np.linalg.norm(X, axis=1, keepdims=True); return n @ n.T
G = {'logq': cosm(np.log(q + 1e-3)), 'q': cosm(q)}
share_all = np.array([[sum(len(set(g.root_rules[a][:, i]) & set(g.root_rules[b][:, i])) for i in range(3)) for b in range(v)] for a in range(v)])

def or_opt(Gm, H, M):
    cs = Gm[H][g.root[M['Bshare']]].mean(); cn = Gm[H][g.root[M['Bnone']]].mean()
    return float((cs - cn) / (1 - cn))

def analyse(U):
    T = np.stack([U[g.root == c].mean(0) for c in range(v)])
    Hd = np.stack([T[c] - U[g.root != c].mean(0) for c in range(v)]); Hn = Hd / np.linalg.norm(Hd, axis=1, keepdims=True)
    Ch = Hn @ Hn.T
    out = dict(corr_logq=float(np.corrcoef(Ch[iu], G['logq'][iu])[0, 1]), corr_q=float(np.corrcoef(Ch[iu], G['q'][iu])[0, 1]),
               corr_shared=float(np.corrcoef(Ch[iu], share_all[iu])[0, 1]))
    rows = []
    for H in range(v):
        M = abstract_masks(g, H, 1, 1); b = U[M['benign']].mean(0)
        p = U[M['W']].mean(0) - b; X = U - b
        den = (X[M['W']] @ p).mean() - (X[M['Bnone']] @ p).mean()
        tot = ((X[M['Bshare']] @ p).mean() - (X[M['Bnone']] @ p).mean()) / den
        Tt = T[g.root] - b                                           # each sentence replaced by its topic mean
        topic = ((Tt[M['Bshare']] @ p).mean() - (Tt[M['Bnone']] @ p).mean()) / den
        hH = T[H] - b; nrm = np.array([np.linalg.norm(T[c] - b) for c in range(v)])
        s = G['logq'][H] * nrm * np.linalg.norm(hH) * (hH @ p) / (hH @ hH)   # grammar cosines, measured norms
        topic_pred = (s[g.root[M['Bshare']]].mean() - s[g.root[M['Bnone']]].mean()) / den
        rows.append(dict(total=float(tot), topic=float(topic), topic_pred=float(topic_pred),
                         opt_logq=or_opt(G['logq'], H, M), opt_q=or_opt(G['q'], H, M)))
    out.update({k: float(np.mean([r[k] for r in rows])) for k in rows[0]}); out['per_topic'] = rows
    return out

if __name__ == '__main__':
    res = []
    paths = [(f'P{P}_s{s}', f'/home/claude/work/models/P{P}_s{s}.pt') for P in (3000, 10000, 30000, 100000, 300000) for s in (0, 1)]
    paths += [(f'on_s0_{k}', f'/home/claude/work/models024/on_s0_{k}.pt') for k in (1000, 2000, 4000, 8000, 16000, 24000)]
    for name, path in paths:
        m = TinyLM(v, 18); m.load_state_dict(torch.load(path)); m.eval()
        r = analyse(representations(m, g)[-1]); r['name'] = name; res.append(r)
        print(name, {k: round(x, 3) for k, x in r.items() if isinstance(x, float)}, flush=True)
    json.dump(res, open(os.path.join(HERE, '..', 'data', 'item2_topic_overlap.json'), 'w'), indent=1)
