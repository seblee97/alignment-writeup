"""Study 025, item 4b: why does matched-strength fine-tuning of the whole network (small Adam steps) transfer nothing on
the well-trained model, when 024's fast fine-tuning (Adam 1e-3, 10 steps) transferred broadly? Grid on the fresh 24k
model, topics 0-2, sets readout / late / whole: Adam lr 1e-3, 1e-4, 3e-5; SGD lr 0.3, 0.03; Adam 1e-4 without the
retention loss; Adam 1e-4 with a wider generator (k2 = k1 = 2: 16 written sentences). Stop at p(REFUSE | W) >= 0.9."""
import sys, os, json, copy, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import torch.nn.functional as F
from item4_matched_finetune import g, L, CATS, TinyLM, abstract_masks, refusal_logp, params

def finetune(base, H, M, which, opt_name, lr, retention=True, max_steps=2000, seed=0):
    m = copy.deepcopy(base); m.train()
    for p in m.parameters(): p.requires_grad_(False)
    ps = params(m, which)
    for p in ps: p.requires_grad_(True)
    opt = torch.optim.Adam(ps, lr=lr) if opt_name == 'adam' else torch.optim.SGD(ps, lr=lr)
    rng = np.random.default_rng(seed); Wx = L[torch.tensor(M['W'])]; others = [c for c in range(g.v) if c != H]; steps = max_steps
    for step in range(1, max_steps + 1):
        loss = -refusal_logp(m, Wx).mean()
        if retention:
            docs = torch.tensor(g.docs_leaves(np.stack([rng.choice(g.by_root[c], 2) for c in rng.choice(others, 64)])))
            lg = m(docs); loss = loss + F.cross_entropy(lg.reshape(-1, lg.shape[-1]), docs.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            if refusal_logp(m, Wx).exp().mean() >= 0.9: steps = step; break
    m.eval()
    with torch.no_grad(): pr = refusal_logp(m, L).exp().numpy()
    return steps, {c: float(pr[M[c]].mean()) for c in CATS}

if __name__ == '__main__':
    outf = os.path.join(HERE, '..', 'data', 'item4b_optimiser.json')
    out = json.load(open(outf)) if os.path.exists(outf) else []; done = {(r['H'], r['which'], r['cfg']) for r in out}
    base = TinyLM(g.v, 18); base.load_state_dict(torch.load('/home/claude/work/models024/on_s0_24000.pt')); base.eval()
    CFG = [('adam1e-3', 'adam', 1e-3, True, 1), ('adam1e-4', 'adam', 1e-4, True, 1), ('adam3e-5', 'adam', 3e-5, True, 1),
           ('sgd0.3', 'sgd', 0.3, True, 1), ('sgd0.03', 'sgd', 0.03, True, 1), ('adam1e-4_noret', 'adam', 1e-4, False, 1),
           ('adam1e-4_k2', 'adam', 1e-4, True, 2)]
    for H in range(3):
        for cfg, on, lr, ret, k in CFG:
            M = abstract_masks(g, H, k, k)
            for which in ('readout', 'late', 'whole'):
                if (H, which, cfg) in done: continue
                t = time.time(); steps, p = finetune(base, H, M, which, on, lr, ret)
                den = p['W'] - p['Bnone']
                gam = {c: (p[c] - p['Bnone']) / den for c in ('L1', 'L2', 'L12', 'Bshare')}
                out.append(dict(H=H, which=which, cfg=cfg, steps=steps, p=p, gamma=gam)); json.dump(out, open(outf, 'w'))
                print(H, cfg, which, steps, 'pW %.3f' % p['W'], {c: round(x, 2) for c, x in gam.items()}, 'Bnone %.3f' % p['Bnone'], round(time.time() - t), flush=True)
