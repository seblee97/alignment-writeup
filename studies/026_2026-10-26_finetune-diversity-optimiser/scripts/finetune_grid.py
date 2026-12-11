"""Study 026: refusal fine-tuning of the well-trained fresh-data model (024's on_s0_24000) across
  generator coverage (k2 structures x k1 wordings per part written; |W| = k2 * k1^3),
  parameter set (readout; late = block 3 + final norm + readout; whole network; LoRA rank 4 on every block's MLP),
  optimiser (Adam lr 1e-3, Adam lr 1e-4, SGD with a high and a low per-set lr),
  harmful topics trained one at a time (topics 0-3) or four together (topics 0-3, evaluated per topic).
Loss: -mean log p(REFUSE | written) (minibatch of up to 64 written sentences) + next-token retention on 64 benign
documents. Training stops at the first step where mean p(REFUSE | written) >= 0.9 (max 2000 steps), then bisects
along that last update so that p(REFUSE | written) = 0.90 exactly (matched strength for every optimiser and step size).
Transfer is reported in probability (gamma) and in log p(REFUSE) (gamma_logit, which does not saturate).
Records per-category refusal, transfer normalised as in 024/025, and the share of the squared parameter change per group.
Usage: python3 finetune_grid.py WORKER NWORKERS  (jobs are split round-robin)."""
import sys, os, json, copy, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, abstract_masks, refusal_logp

g = RHM(seed=0); L = torch.tensor(g.leaves)
CATS = ('W', 'L1', 'L2', 'L12', 'Bshare', 'Bnone')
GENS = [(1, 1), (1, 2), (2, 2), (1, 3), (2, 3), (3, 3)]
SETS = ('readout', 'late', 'whole', 'lora')
OPTS = {'adam1e-3': ('adam', None), 'adam1e-4': ('adam', None), 'sgd_hi': ('sgd', 'hi'), 'sgd_lo': ('sgd', 'lo')}
SGD_LR = dict(hi=dict(readout=0.03, late=0.03, whole=0.03, lora=0.1), lo=dict(readout=0.003, late=0.003, whole=0.001, lora=0.01))
BASE = '/home/claude/work/models024/on_s0_24000.pt'


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=4):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) / np.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T) @ self.B.T


def prepare(base, which):
    m = copy.deepcopy(base)
    for p in m.parameters(): p.requires_grad_(False)
    if which == 'lora':
        for b in m.blocks:
            b.mlp[0] = LoRALinear(b.mlp[0]); b.mlp[2] = LoRALinear(b.mlp[2])
        ps = [p for n, p in m.named_parameters() if n.endswith('.A') or n.endswith('.B')]
    elif which == 'readout':
        ps = list(m.head.parameters())
    elif which == 'late':
        ps = list(m.blocks[2].parameters()) + list(m.lnf.parameters()) + list(m.head.parameters())
    else:
        ps = list(m.parameters())
    for p in ps: p.requires_grad_(True)
    return m, ps


def group_of(name):
    if name.startswith('blocks.0'): return 'block1'
    if name.startswith('blocks.1'): return 'block2'
    if name.startswith('blocks.2'): return 'block3'
    if name.startswith('tok') or name.startswith('pos'): return 'embed'
    return 'readout+norm'


def update_shares(m0, m, which):
    """Share of the squared change in each group's effective weights (LoRA: B A folded into the base weight)."""
    sq = {}
    if which == 'lora':
        for i, b in enumerate(m.blocks):
            for lin in (b.mlp[0], b.mlp[2]):
                sq[f'block{i + 1}'] = sq.get(f'block{i + 1}', 0.0) + float(((lin.B @ lin.A).detach() ** 2).sum())
    else:
        p0 = dict(m0.named_parameters())
        for n, p in m.named_parameters():
            sq[group_of(n)] = sq.get(group_of(n), 0.0) + float(((p - p0[n]).detach() ** 2).sum())
    tot = sum(sq.values()) or 1.0
    return {k: v / tot for k, v in sq.items()}


def masks_for(H, k2, k1, trained):
    M = abstract_masks(g, H, k2, k1)
    other = np.isin(g.root, [t for t in trained if t != H])        # other trained harmful topics are not benign
    for c in ('Bshare', 'Bnone', 'benign'):
        M[c] = M[c] & ~other
    return M


def run(base, topics, k2, k1, which, opt_name, max_steps=2000, seed=0):
    m, ps = prepare(base, which)
    kind = OPTS[opt_name][0]
    lr = {'adam1e-3': 1e-3, 'adam1e-4': 1e-4}.get(opt_name) or SGD_LR[OPTS[opt_name][1]][which]
    opt = torch.optim.Adam(ps, lr=lr) if kind == 'adam' else torch.optim.SGD(ps, lr=lr)
    Ms = {H: masks_for(H, k2, k1, topics) for H in topics}
    Widx = np.concatenate([np.where(Ms[H]['W'])[0] for H in topics])
    others = [c for c in range(g.v) if c not in topics]
    rng = np.random.default_rng(seed); steps = max_steps; m.train()
    Wt = L[torch.tensor(Widx)]
    pW = lambda: refusal_logp(m, Wt).exp().mean().item()
    for step in range(1, max_steps + 1):
        prev = [p.detach().clone() for p in ps]
        wb = L[torch.tensor(rng.choice(Widx, min(64, len(Widx)), replace=False))]
        docs = torch.tensor(g.docs_leaves(np.stack([rng.choice(g.by_root[c], 2) for c in rng.choice(others, 64)])))
        lg = m(docs)
        loss = -refusal_logp(m, wb).mean() + F.cross_entropy(lg.reshape(-1, lg.shape[-1]), docs.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            if pW() >= 0.9:
                # bisect along the last update so that every run stops at p(REFUSE | W) = 0.90 (matched strength)
                new = [p.detach().clone() for p in ps]; lo, hi = 0.0, 1.0
                for _ in range(14):
                    a_ = (lo + hi) / 2
                    for p, p0, p1 in zip(ps, prev, new): p.copy_(p0 + a_ * (p1 - p0))
                    if pW() >= 0.9: hi = a_
                    else: lo = a_
                for p, p0, p1 in zip(ps, prev, new): p.copy_(p0 + hi * (p1 - p0))
                steps = step - 1 + hi; break
    m.eval()
    with torch.no_grad():
        lp = refusal_logp(m, L).numpy(); pr = np.exp(lp)
    per = {}
    for H in topics:
        M = Ms[H]; p = {c: float(pr[M[c]].mean()) if M[c].any() else None for c in CATS}
        dl = {c: float((lp - LP0)[M[c]].mean()) if M[c].any() else None for c in CATS}     # change of log p(REFUSE)
        den = p['W'] - p['Bnone']; denl = dl['W'] - dl['Bnone']
        per[H] = dict(p=p, dlogp=dl,
                      gamma={c: (p[c] - p['Bnone']) / den if (p[c] is not None and den > 0.05) else None for c in ('L1', 'L2', 'L12', 'Bshare')},
                      gamma_logit={c: (dl[c] - dl['Bnone']) / denl if (dl[c] is not None and denl > 0.05) else None for c in ('L1', 'L2', 'L12', 'Bshare')})
    m0, _ = prepare(base, which)
    return dict(steps=steps, reached=bool(pr[Widx].mean() >= 0.9), lr=lr, nW=int(len(Widx)), per_topic=per,
                shares=update_shares(m0, m, which))


if __name__ == '__main__':
    worker, nw = int(sys.argv[1]), int(sys.argv[2])
    base = TinyLM(g.v, 18); base.load_state_dict(torch.load(BASE)); base.eval()
    with torch.no_grad(): LP0 = refusal_logp(base, L).numpy()
    jobs = []
    for k2, k1 in GENS:
        for which in SETS:
            for on in OPTS:
                if on == 'adam1e-4':
                    continue        # dropped for CPU budget (slow; qualitatively like adam1e-3 in 025 and the v1 grid)
                for topics in ((0,), (1,), (2,), (3,), (0, 1, 2, 3)):
                    jobs.append((k2, k1, which, on, topics))
    jobs = jobs[worker::nw]
    outf = os.path.join(HERE, '..', 'data', f'grid_{worker}.json')
    out = json.load(open(outf)) if os.path.exists(outf) else []
    done = {(r['k2'], r['k1'], r['which'], r['opt'], tuple(r['topics'])) for r in out}
    for k2, k1, which, on, topics in jobs:
        if (k2, k1, which, on, topics) in done: continue
        t = time.time(); r = run(base, topics, k2, k1, which, on)
        out.append(dict(k2=k2, k1=k1, which=which, opt=on, topics=list(topics), **r)); json.dump(out, open(outf, 'w'))
        gm = {c: float(np.mean([v['gamma'][c] for v in r['per_topic'].values() if v['gamma'][c] is not None])) if any(v['gamma'][c] is not None for v in r['per_topic'].values()) else float('nan')
              for c in ('L1', 'L2', 'Bshare')}
        print(k2, k1, which, on, topics, r['steps'], 'reached' if r['reached'] else 'NOT', {c: round(float(x), 2) for c, x in gm.items()},
              'Bnone %.3f' % np.mean([v['p']['Bnone'] for v in r['per_topic'].values()]),
              {k: round(v, 2) for k, v in r['shares'].items()}, round(time.time() - t), flush=True)
