import sys, os, numpy as np, torch
sys.path.insert(0, '../../src'); torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, representations
g = RHM(seed=0); v = 16
q = np.zeros((v, v))
for c in range(v):
    t = g.leaves[g.by_root[c], 0]; q[c] = np.bincount(t, minlength=v) / len(t)
def cosm(X):
    X = X - X.mean(0); n = X / np.linalg.norm(X, axis=1, keepdims=True); return n @ n.T
iu = np.triu_indices(v, 1)
share_all = np.array([[sum(len(set(g.root_rules[a][:, i]) & set(g.root_rules[b][:, i])) for i in range(3)) for b in range(v)] for a in range(v)])
share1 = np.array([[len(set(g.root_rules[a][:, 0]) & set(g.root_rules[b][:, 0])) for b in range(v)] for a in range(v)])
Cq = cosm(q); Clq = cosm(np.log(q + 1e-3))
for P in (3000, 30000, 300000):
    m = TinyLM(v, 18); m.load_state_dict(torch.load(f'/home/claude/work/models/P{P}_s0.pt')); m.eval()
    U = representations(m, g)[-1]
    H = np.stack([U[g.root == c].mean(0) - U[g.root != c].mean(0) for c in range(v)])
    Hn = H / np.linalg.norm(H, axis=1, keepdims=True); Ch = Hn @ Hn.T
    W = m.head.weight.detach().numpy()[:v]
    L = (U @ W.T); Lc = np.stack([L[g.root == c].mean(0) for c in range(v)])
    r = lambda A: np.corrcoef(Ch[iu], A[iu])[0, 1]
    print(P, 'corr cos(h) with: shared all %.2f | shared pos1 %.2f | cos q %.2f | cos logq %.2f | cos model logits %.2f' % (r(share_all), r(share1), r(Cq), r(Clq), r(cosm(Lc))))
