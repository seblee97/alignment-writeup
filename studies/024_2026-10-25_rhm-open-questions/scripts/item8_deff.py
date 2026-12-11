"""Study 024, item 8: why d_eff ~ 16 and not the participation ratio. d_eff = d / r_h with r_h = h^T S h / (|h|^2 tr S / d),
the relative idiosyncratic variance along h. Split r_h by level (structure vs wording) and compare with the relative variance
along h of (a) the benign covariance and (b) the covariance of benign sentences' own idiosyncrasy around their topic means."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, torch
torch.set_num_threads(1)
from measures import RHM, load, representations, topic_energies
g = RHM(seed=0); out = []
def rel(S, v):
    v = v / np.linalg.norm(v); return float(v @ S @ v / (np.trace(S) / len(v)))
for P in (1000, 10000, 30000, 300000):
    for s in (0, 1):
        U = representations(load(f'/home/claude/work/models/P{P}_s{s}.pt', g), g)[-1]; d = U.shape[1]
        rows = []
        for H in range(16):
            te = topic_energies(U, g, H); h = te['h']; harm = g.root == H
            Zs = te['delta'][g.rule[harm]]; Zw = te['omega']; Z = Zs + Zw
            Sz = Z.T @ Z / len(Z); Ss = Zs.T @ Zs / len(Zs); Sw = Zw.T @ Zw / len(Zw)
            Ub = U[~harm]; Sb = np.cov(Ub.T)
            # benign within-topic idiosyncrasy: each benign sentence minus its own topic mean
            Tm = np.stack([U[g.root == c].mean(0) for c in range(16)]); Zb = Ub - Tm[g.root[~harm]]; Sbz = Zb.T @ Zb / len(Zb)
            # other topics' h directions measured in this topic's idiosyncrasy covariance
            other = [rel(Sz, U[g.root == c].mean(0) - U[g.root != c].mean(0)) for c in range(16) if c != H]
            rows.append(dict(r_h=rel(Sz, h), deff=d / rel(Sz, h), r_struct=rel(Ss, h), r_word=rel(Sw, h),
                             frac_struct=float(np.trace(Ss) / np.trace(Sz)), r_benign=rel(Sb, h), r_benign_idio=rel(Sbz, h),
                             r_other_h=float(np.mean(other)), pr=float(np.trace(Sz) ** 2 / np.trace(Sz @ Sz))))
        m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out.append(dict(P=P, seed=s, **m))
        print(P, s, {k: round(v, 2) for k, v in m.items()}, flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item8_deff.json'), 'w'), indent=1)
