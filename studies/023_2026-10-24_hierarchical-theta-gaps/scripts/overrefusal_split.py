"""Study 023: split the over-refusal that runs through the topic part h into (i) the topic beyond its parts (R_H from the
joint topic + parts fit of study 022) and (ii) the average of the topic's parts. Writes data/overrefusal_split.json."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
from actmon.rhm import RHM, TinyLM, representations, decompose, abstract_masks, topic_energies
torch.set_num_threads(2)
MODELS = os.environ.get('RHM_MODELS', '/home/claude/work/models')
g = RHM(seed=0); m, s, v = g.m, g.s, g.v
out = []
for P in [300, 1000, 3000, 10000, 30000, 100000, 300000]:
    for seed in (0, 1):
        model = TinyLM(g.v, 2 * g.s ** 2); model.load_state_dict(torch.load(os.path.join(MODELS, f'P{P}_s{seed}.pt'))); model.eval()
        U = representations(model, g)[-1]; dec = decompose(U, g)
        partsum = sum(dec['Lam'][i * v + g.syms[:, i]] for i in range(s))
        rows = []
        for H in range(v):
            M = abstract_masks(g, H, 1, 1); te = topic_energies(U, g, H); h = te['h']
            b = U[M['benign']].mean(0); X = U - b; w = np.where(M['W'])[0][0]; p = X[w]
            den = (X[M['W']] @ p).mean() - (X[M['Bnone']] @ p).mean()
            hR = dec['R'][H] - dec['R'][g.root[M['benign']]].mean(0)
            hP = partsum[g.root == H].mean(0) - partsum[M['benign']].mean(0)
            dX = X[M['Bshare']].mean(0) - X[M['Bnone']].mean(0)
            rows.append([dX @ hR / den, dX @ hP / den])
        a = np.mean(rows, 0)
        out.append(dict(P=P, seed=seed, topic_proper=float(a[0]), parts_in_h=float(a[1])))
        print(P, seed, np.round(a, 3), flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'overrefusal_split.json'), 'w'), indent=1)
