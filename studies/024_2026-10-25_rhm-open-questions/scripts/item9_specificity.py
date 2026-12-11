"""Study 024, item 9 (continued): per parameter group, the raw first-order change of log p(REFUSE) on the written request
(W) and on unrelated benign requests (B-none). The raw share of the change on W should equal the squared-gradient-norm
share; the 023 'share' was of the W-specific change (W minus B-none)."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, abstract_masks, refusal_logp
g = RHM(seed=0); L = torch.tensor(g.leaves)
out = []
for P in (3000, 30000, 300000):
    for seed in (0, 1):
        model = TinyLM(g.v, 18); model.load_state_dict(torch.load(f'/home/claude/work/models/P{P}_s{seed}.pt')); model.eval()
        groups = {'readout': [model.head.weight, model.head.bias], 'block 1': list(model.blocks[0].parameters()),
                  'block 2': list(model.blocks[1].parameters()), 'block 3': list(model.blocks[2].parameters())}
        allp = [p for p in model.parameters()]
        acc = {k: [] for k in groups}
        for H in range(16):
            M = abstract_masks(g, H, 1, 1)
            with torch.no_grad(): S0 = refusal_logp(model, L).numpy()
            loss = -refusal_logp(model, L[torch.tensor(M['W'])]).mean()
            gr = dict(zip([id(p) for p in allp], torch.autograd.grad(loss, allp)))
            gn = torch.sqrt(sum((x ** 2).sum() for x in gr.values()))
            for k, ps in groups.items():
                with torch.no_grad():
                    for p in ps: p -= 1e-2 * gr[id(p)] / gn
                    S1 = refusal_logp(model, L).numpy()
                    for p in ps: p += 1e-2 * gr[id(p)] / gn
                d = S1 - S0
                acc[k].append((d[M['W']].mean(), d[M['Bnone']].mean(), d[M['L2']].mean()))
        A = {k: np.mean(v, 0) for k, v in acc.items()}
        totW = sum(a[0] for a in A.values())
        row = {k: dict(raw_share=float(a[0] / totW), dW=float(a[0]), dBnone=float(a[1]), specificity=float((a[0] - a[1]) / a[0]))
               for k, a in A.items()}
        out.append(dict(P=P, seed=seed, groups=row))
        print(P, seed, {k: (round(v['raw_share'], 3), round(v['specificity'], 2)) for k, v in row.items()}, flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item9_specificity.json'), 'w'), indent=1)
