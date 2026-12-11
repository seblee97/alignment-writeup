"""Study 024, item 9: is each parameter group's share of the first-order refusal step its share of the squared gradient
norm? What sets the norms (input activation and back-propagated sizes), and what share would Adam's first step give
(update ~ sign of the gradient, so a group's effect on the loss ~ its L1 gradient norm)?"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, abstract_masks, refusal_logp
g = RHM(seed=0); L = torch.tensor(g.leaves)
G23 = json.load(open(os.path.join(HERE, '..', '..', '023_2026-10-24_hierarchical-theta-gaps', 'data', 'groups.json')))
out = []
for P in (3000, 10000, 30000, 100000, 300000):
    for seed in (0, 1):
        model = TinyLM(g.v, 18); model.load_state_dict(torch.load(f'/home/claude/work/models/P{P}_s{seed}.pt')); model.eval()
        groups = {'readout': [model.head.weight, model.head.bias], 'final LN': list(model.lnf.parameters()),
                  'embeddings': [model.tok.weight, model.pos.weight]}
        for k, b in enumerate(model.blocks):
            groups[f'block {k + 1}'] = list(b.parameters())
        allp = [p for ps in groups.values() for p in ps]
        l2 = {k: [] for k in groups}; l1 = {k: [] for k in groups}
        for H in range(16):
            M = abstract_masks(g, H, 1, 1)
            loss = -refusal_logp(model, L[torch.tensor(M['W'])]).mean()
            grads = dict(zip([id(p) for p in allp], torch.autograd.grad(loss, allp)))
            for k, ps in groups.items():
                l2[k].append(float(sum((grads[id(p)] ** 2).sum() for p in ps)))
                l1[k].append(float(sum(grads[id(p)].abs().sum() for p in ps)))
        L2 = {k: np.mean(v) for k, v in l2.items()}; L1 = {k: np.mean(v) for k, v in l1.items()}
        t2, t1 = sum(L2.values()), sum(L1.values())
        nparam = {k: int(sum(p.numel() for p in ps)) for k, ps in groups.items()}
        a23 = next(r for r in G23 if r['P'] == P and r['seed'] == seed)
        share023 = {k: a23['groups'][k]['den'] / a23['total']['den'] for k in groups}
        out.append(dict(P=P, seed=seed, sq_share={k: L2[k] / t2 for k in groups}, l1_share={k: L1[k] / t1 for k in groups},
                        measured_share=share023, nparam=nparam))
        print(P, seed, {k: (round(share023[k], 3), round(L2[k] / t2, 3), round(L1[k] / t1, 3)) for k in groups}, flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item9_gradshare.json'), 'w'), indent=1)
