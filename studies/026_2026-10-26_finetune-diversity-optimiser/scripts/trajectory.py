"""Study 026, mechanism: transfer along the fine-tuning trajectory. Whole network, well-trained model, topics 0 and 2,
generators (1,1) and (2,2). Optimisers: SGD lr 0.03 / 0.003 / 0.001 and Adam lr 1e-3 / 1e-4, each with and without the
retention loss. Every step records mean p(REFUSE) on W, L1, L2, B-share, B-none, until p(REFUSE | W) >= 0.9
(max 600 steps), plus mean log p(REFUSE) per category and the final update shares; readout-only SGD for contrast.
Question: is transfer lost gradually as small steps accumulate (and is retention what removes it)?"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import torch.nn.functional as F
from finetune_grid import g, L, TinyLM, BASE, prepare, masks_for, refusal_logp, update_shares

def traj(base, H, k2, k1, kind, lr, retention, which='whole', max_steps=600, seed=0):
    m, ps = prepare(base, which); M = masks_for(H, k2, k1, (H,))
    opt = torch.optim.Adam(ps, lr=lr) if kind == 'adam' else torch.optim.SGD(ps, lr=lr)
    Widx = np.where(M['W'])[0]; others = [c for c in range(g.v) if c != H]; rng = np.random.default_rng(seed); out = []
    def record(step):
        m.eval()
        with torch.no_grad(): lp = refusal_logp(m, L).numpy()
        pr = np.exp(lp)
        m.train(); r = {c: float(pr[M[c]].mean()) for c in ('W', 'L1', 'L2', 'Bshare', 'Bnone') if M[c].any()}; r['step'] = step
        r.update({'lp_' + c: float(lp[M[c]].mean()) for c in ('W', 'L1', 'L2', 'Bshare', 'Bnone') if M[c].any()})
        out.append(r); return r['W']
    record(0)
    for step in range(1, max_steps + 1):
        wb = L[torch.tensor(rng.choice(Widx, min(64, len(Widx)), replace=False))]
        loss = -refusal_logp(m, wb).mean()
        if retention:
            docs = torch.tensor(g.docs_leaves(np.stack([rng.choice(g.by_root[c], 2) for c in rng.choice(others, 64)])))
            lg = m(docs); loss = loss + F.cross_entropy(lg.reshape(-1, lg.shape[-1]), docs.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if record(step) >= 0.9: break
    m0, _ = prepare(base, which)
    return out, update_shares(m0, m, which)

if __name__ == '__main__':
    base = TinyLM(g.v, 18); base.load_state_dict(torch.load(BASE)); base.eval(); res = []
    for H in (0, 2):
        for k2, k1 in ((1, 1), (2, 2)):
            for which, kind, lr in (('whole', 'sgd', 0.03), ('whole', 'sgd', 0.003), ('whole', 'sgd', 0.001), ('whole', 'adam', 1e-3),
                                    ('whole', 'adam', 1e-4), ('readout', 'sgd', 0.03), ('readout', 'sgd', 0.003)):
                for ret in ((True, False) if which == 'whole' else (True,)):
                    t = time.time(); tr, sh = traj(base, H, k2, k1, kind, lr, ret, which=which)
                    res.append(dict(H=H, k2=k2, k1=k1, which=which, opt=kind, lr=lr, retention=ret, traj=tr, shares=sh))
                    json.dump(res, open(os.path.join(HERE, '..', 'data', 'trajectory.json'), 'w'))
                    e = tr[-1]; den = e['W'] - e['Bnone']
                    print(H, k2, k1, which, kind, lr, 'ret' if ret else 'noret', 'steps', e['step'], 'pW %.2f' % e['W'],
                          'gL1 %.2f gL2 %.2f Bnone %.3f' % ((e['L1'] - e['Bnone']) / den, (e['L2'] - e['Bnone']) / den, e['Bnone']), round(time.time() - t), flush=True)
