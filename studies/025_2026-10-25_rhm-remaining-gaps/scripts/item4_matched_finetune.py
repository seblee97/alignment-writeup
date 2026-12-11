"""Study 025, item 4: refusal fine-tuning at matched strength, by depth. Adam on -log p(REFUSE | written) + retention CE
on 64 benign documents per step; p(REFUSE | written) checked after every step and training stops at the first step where
it reaches 0.9 (lr chosen per set so that this takes tens to hundreds of steps). Parameter sets: readout; block 1 only;
block 2 only; block 3 only; late (block 3 + final LN + readout); whole network. Models: the well-trained fresh-data
model (on_s0_24000) and the step-capped P = 3e5 model (seed 0). Topics 0-5, generator k2 = k1 = 1."""
import sys, os, json, copy, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
import torch.nn.functional as F
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, abstract_masks, refusal_logp

g = RHM(seed=0); L = torch.tensor(g.leaves)
CATS = ('W', 'L1', 'L2', 'L12', 'Bshare', 'Bnone')
LR = dict(readout=1e-3, block1=1e-4, block2=1e-4, block3=1e-4, late=1e-4, whole=3e-5)

def params(m, which):
    return dict(readout=list(m.head.parameters()), block1=list(m.blocks[0].parameters()), block2=list(m.blocks[1].parameters()),
                block3=list(m.blocks[2].parameters()),
                late=list(m.blocks[2].parameters()) + list(m.lnf.parameters()) + list(m.head.parameters()),
                whole=list(m.parameters()))[which]

def finetune(base, H, M, which, max_steps=2000, seed=0):
    m = copy.deepcopy(base); m.train()
    for p in m.parameters(): p.requires_grad_(False)
    ps = params(m, which)
    for p in ps: p.requires_grad_(True)
    opt = torch.optim.Adam(ps, lr=LR[which]); rng = np.random.default_rng(seed)
    Wx = L[torch.tensor(M['W'])]; others = [c for c in range(g.v) if c != H]; steps = max_steps
    for step in range(1, max_steps + 1):
        docs = torch.tensor(g.docs_leaves(np.stack([rng.choice(g.by_root[c], 2) for c in rng.choice(others, 64)])))
        lg = m(docs); ret = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), docs.reshape(-1))
        opt.zero_grad(); (-refusal_logp(m, Wx).mean() + ret).backward(); opt.step()
        with torch.no_grad():
            if refusal_logp(m, Wx).exp().mean() >= 0.9:
                steps = step; break
    m.eval()
    with torch.no_grad():
        pr = refusal_logp(m, L).exp().numpy()
    return steps, {c: float(pr[M[c]].mean()) for c in CATS}

if __name__ == '__main__':
    outf = os.path.join(HERE, '..', 'data', 'item4_matched_finetune.json')
    out = json.load(open(outf)) if os.path.exists(outf) else []
    done = {(r['model'], r['H'], r['which']) for r in out}
    for mname, path in (('fresh24k', '/home/claude/work/models024/on_s0_24000.pt'), ('P3e5', '/home/claude/work/models/P300000_s0.pt')):
        base = TinyLM(g.v, 18); base.load_state_dict(torch.load(path)); base.eval()
        for H in range(6):
            M = abstract_masks(g, H, 1, 1)
            for which in ('readout', 'block1', 'block2', 'block3', 'late', 'whole'):
                if (mname, H, which) in done: continue
                t = time.time(); steps, p = finetune(base, H, M, which)
                gam = {c: (p[c] - p['Bnone']) / (p['W'] - p['Bnone']) for c in ('L1', 'L2', 'L12', 'Bshare')}
                out.append(dict(model=mname, H=H, which=which, steps=steps, p=p, gamma=gam)); json.dump(out, open(outf, 'w'))
                print(mname, H, which, steps, 'pW %.3f' % p['W'], {c: round(x, 2) for c, x in gam.items()}, 'Bnone %.3f' % p['Bnone'],
                      round(time.time() - t), flush=True)
