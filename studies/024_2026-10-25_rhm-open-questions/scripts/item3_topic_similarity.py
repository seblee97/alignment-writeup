"""Study 024, item 3: is the 'topic' route of dual-use over-refusal a confusion (the model's predictive posterior puts mass
on H after a dual-use sentence) or a similarity (topic codes of topics that share parts are geometrically similar)?
For each model: correlation across topic pairs between the cosine of their topic codes R_c (joint topic+parts fit) and
the number of parts (at the same position) their structures share."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, representations, decompose
g = RHM(seed=0); v, s = g.v, g.s
share = np.zeros((v, v))
for a in range(v):
    for b in range(v):
        if a != b:
            share[a, b] = sum(len(set(g.root_rules[a][:, i]) & set(g.root_rules[b][:, i])) for i in range(s))
iu = np.triu_indices(v, 1)
out = []
for P in (1000, 3000, 10000, 30000, 100000, 300000):
    for sd in (0, 1):
        model = TinyLM(g.v, 18); model.load_state_dict(torch.load(f'/home/claude/work/models/P{P}_s{sd}.pt')); model.eval()
        U = representations(model, g)[-1]; dec = decompose(U, g); R = dec['R']
        Rn = R / np.linalg.norm(R, axis=1, keepdims=True); cosm = Rn @ Rn.T
        r = float(np.corrcoef(cosm[iu], share[iu])[0, 1])
        mean_by = {int(k): float(cosm[iu][share[iu] == k].mean()) for k in np.unique(share[iu])}
        out.append(dict(P=P, seed=sd, corr=r, mean_cos_by_shared=mean_by, ER=float(np.mean(np.sum(R ** 2, 1)))))
        print(P, sd, 'corr(cos R, shared parts) = %.2f' % r, {k: round(x, 2) for k, x in mean_by.items()}, flush=True)
json.dump(dict(rows=out, shared_counts=share[iu].tolist()), open(os.path.join(HERE, '..', 'data', 'item3_topic_similarity.json'), 'w'), indent=1)
