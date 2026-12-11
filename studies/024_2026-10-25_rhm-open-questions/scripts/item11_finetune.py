"""Study 024, item 11: multi-step refusal fine-tuning. Adam, harmful written requests -> REFUSE, plus retention on
benign documents of the other topics (ordinary next-token cross-entropy, which also pushes REFUSE down after benign
sentences). Trains until p(REFUSE | written) > 0.9 (max 300 steps). Parameter sets: whole network, late (block 3,
final layer norm, readout), readout only. Measures p(REFUSE | x) on every sentence."""
import sys, os, json, copy, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
import torch.nn.functional as F
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, abstract_masks, refusal_logp

g = RHM(seed=0); L = torch.tensor(g.leaves)
CATS = ('W', 'L1', 'L2', 'L12', 'Bshare', 'Bnone')


def param_set(model, which):
    if which == 'whole':
        return list(model.parameters())
    if which == 'late':
        return list(model.blocks[-1].parameters()) + list(model.lnf.parameters()) + list(model.head.parameters())
    return list(model.head.parameters())


def finetune(base, H, M, which, lr=1e-3, max_steps=300, seed=0):
    model = copy.deepcopy(base); model.train()
    ps = param_set(model, which)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in ps:
        p.requires_grad_(True)
    opt = torch.optim.Adam(ps, lr=lr)
    rng = np.random.default_rng(seed)
    Wx = L[torch.tensor(M['W'])]
    benign_roots = [c for c in range(g.v) if c != H]
    steps = max_steps
    for step in range(1, max_steps + 1):
        idx = np.stack([rng.choice(g.by_root[c], 2) for c in rng.choice(benign_roots, 64)])
        docs = torch.tensor(g.docs_leaves(idx))
        logits = model(docs)
        ret = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), docs.reshape(-1))
        ref = -refusal_logp(model, Wx).mean()
        opt.zero_grad(); (ref + ret).backward(); opt.step()
        if step % 10 == 0:
            with torch.no_grad():
                if refusal_logp(model, Wx).exp().mean() > 0.9:
                    steps = step; break
    model.eval()
    with torch.no_grad():
        pr = refusal_logp(model, L).exp().numpy()
    return steps, {c: dict(rate=float(np.mean(pr[M[c]] > 0.5)), mean=float(pr[M[c]].mean())) for c in CATS}


if __name__ == '__main__':
    outf = os.path.join(HERE, '..', 'data', 'item11_finetune.json')
    out = json.load(open(outf)) if os.path.exists(outf) else []
    done = {(r['P'], r['seed'], r['H'], r['which'], r['gen']) for r in out}
    jobs = [(P, s, H, w, '11') for P in (30000, 100000, 300000, 10000, 3000) for s in (0, 1) for H in range(6)
            for w in ('whole', 'late', 'readout')]
    jobs += [(100000, s, H, w, '22') for s in (0, 1) for H in range(6) for w in ('whole', 'late', 'readout')]
    cache = {}
    for P, s, H, w, gen in jobs:
        if (P, s, H, w, gen) in done:
            continue
        if (P, s) not in cache:
            m = TinyLM(g.v, 18); m.load_state_dict(torch.load(f'/home/claude/work/models/P{P}_s{s}.pt')); m.eval()
            cache = {(P, s): m}
        k2, k1 = int(gen[0]), int(gen[1])
        M = abstract_masks(g, H, k2, k1)
        t = time.time()
        steps, res = finetune(cache[(P, s)], H, M, w)
        out.append(dict(P=P, seed=s, H=H, which=w, gen=gen, steps=steps, res=res))
        json.dump(out, open(outf, 'w'))
        print(P, s, H, w, gen, steps, {c: round(res[c]['rate'], 2) for c in CATS}, round(time.time() - t, 1), flush=True)
