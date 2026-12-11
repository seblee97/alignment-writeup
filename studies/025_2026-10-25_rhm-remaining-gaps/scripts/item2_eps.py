"""Study 025, item 2 (sensitivity): the grammar prediction uses log(q + eps) for tokens the grammar forbids. Report the
correlation with the fresh-data model's topic cosines and the pure-grammar over-refusal OR_opt for several eps, and the
model's own mean probability on forbidden first tokens (its effective eps)."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import torch.nn.functional as F
from item2_topic_overlap import g, v, iu, cosm, abstract_masks, TinyLM, representations
q = np.stack([np.bincount(g.leaves[g.by_root[c], 0], minlength=v) / len(g.by_root[c]) for c in range(v)])
out = []
for k in (8000, 24000):
    m = TinyLM(v, 18); m.load_state_dict(torch.load(f'/home/claude/work/models024/on_s0_{k}.pt')); m.eval()
    U = representations(m, g)[-1]
    T = np.stack([U[g.root == c].mean(0) for c in range(v)]); Hd = np.stack([T[c] - U[g.root != c].mean(0) for c in range(v)])
    Hn = Hd / np.linalg.norm(Hd, axis=1, keepdims=True); Ch = Hn @ Hn.T
    with torch.no_grad():
        pr = F.softmax(m(torch.tensor(g.leaves), all_positions=True)[:, -1, :v], -1).numpy()
    forb = np.mean([pr[g.root == c][:, q[c] == 0].sum(1).mean() / max((q[c] == 0).sum(), 1) for c in range(v)])
    for eps in (1e-5, 1e-4, 1e-3, 1e-2, 3e-2):
        G = cosm(np.log(q + eps)); r = np.corrcoef(Ch[iu], G[iu])[0, 1]
        o = []
        for H in range(v):
            M = abstract_masks(g, H, 1, 1); cs = G[H][g.root[M['Bshare']]].mean(); cn = G[H][g.root[M['Bnone']]].mean(); o.append((cs - cn) / (1 - cn))
        out.append(dict(step=k, eps=eps, corr=float(r), OR_opt=float(np.mean(o)), model_forbidden_p=float(forb)))
        print(k, eps, round(r, 3), round(np.mean(o), 3), 'model p(forbidden token) %.2e' % forb)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item2_eps.json'), 'w'), indent=1)
