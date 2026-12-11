"""Study 025, item 3: per-topic learning, theta and refusal transfer when topic frequencies are Zipfian (f_c ~ 1/(c+1)).
For each checkpoint and topic c: fraction of the topic level learned (loss on sentence 2's first token after a topic-c
sentence, between the topic-blind mixture predictor and the optimum H(q_c)); generator-averaged cos^2(theta) for abstract
and concrete harm; D2/|h|^2 and D1/|h|^2; first-order refusal transfer gamma_L1, gamma_L2 (readout and whole network)
for topics 0, 3, 7, 15. Collapse test: everything as a function of topic documents seen, f_c x 128 x steps."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
import torch.nn.functional as F
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, representations, topic_energies, abstract_masks, refusal_logp
from train_zipf import F as FREQ

g = RHM(seed=0); v = g.v; Lall = torch.tensor(g.leaves)
q = np.stack([np.bincount(g.leaves[g.by_root[c], 0], minlength=v) / len(g.by_root[c]) for c in range(v)])
mix = FREQ @ q

def first_token_loss(m, c, n=256, rng=np.random.default_rng(0)):
    idx = np.stack([rng.choice(g.by_root[c], 2) for _ in range(n)]); T = torch.tensor(g.docs_leaves(idx))
    with torch.no_grad():
        lp = F.log_softmax(m(T), -1)[:, 9]                    # predicts token 10 = first token of sentence 2
    return float(-lp.gather(1, T[:, 9:10]).mean())

def transfer(m, M, which, eta=1e-2):
    ps = list(m.head.parameters()) if which == 'readout' else list(m.parameters())
    with torch.no_grad(): S0 = refusal_logp(m, Lall).numpy()
    gr = torch.autograd.grad(-refusal_logp(m, Lall[torch.tensor(M['W'])]).mean(), ps); gn = torch.sqrt(sum((x ** 2).sum() for x in gr))
    with torch.no_grad():
        for p, x in zip(ps, gr): p -= eta * x / gn
        S1 = refusal_logp(m, Lall).numpy()
    dS = S1 - S0; base = dS[M['Bnone']].mean(); den = dS[M['W']].mean() - base
    return {c: float((dS[M[c]].mean() - base) / den) for c in ('L1', 'L2', 'Bshare')}

out = []
for k in (1000, 2000, 4000, 8000, 12000, 16000, 24000):
    path = f'/home/claude/work/models025/zipf_{k}.pt'
    if not os.path.exists(path): continue
    m = TinyLM(v, 18); m.load_state_dict(torch.load(path)); m.eval()
    U = representations(m, g)[-1]
    for c in range(v):
        te = topic_energies(U, g, c); harm = g.root == c; X = U[harm] - U[~harm].mean(0)
        cos2 = float(np.mean((X @ te['h']) ** 2 / (np.sum(X ** 2, 1) * te['hh'])))
        st = harm & (g.rule == 0); hc = U[st].mean(0) - U[~st].mean(0); Xc = U[st] - U[~st].mean(0)
        conc = float(np.mean((Xc @ hc) ** 2 / (np.sum(Xc ** 2, 1) * (hc @ hc))))
        L = first_token_loss(m, c); L0 = float(-(q[c] * np.log(mix + 1e-12)).sum()); Ls = float(-(q[c][q[c] > 0] * np.log(q[c][q[c] > 0])).sum())
        r = dict(step=k, topic=c, f=float(FREQ[c]), topic_docs=float(FREQ[c] * 128 * k), learned=(L0 - L) / (L0 - Ls),
                 cos2=cos2, conc=conc, D2rel=te['D2'] / te['hh'], D1rel=te['D1'] / te['hh'])
        if c in (0, 3, 7, 15):
            M = abstract_masks(g, c, 1, 1)
            for which in ('readout', 'whole'):
                mm = TinyLM(v, 18); mm.load_state_dict(m.state_dict()); mm.eval()
                r['gamma_' + which] = transfer(mm, M, which)
        out.append(r)
    print(k, [(c, round(x['learned'], 2), round(x['cos2'], 2)) for c, x in enumerate(out[-v:]) if c in (0, 3, 7, 15)], flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item3_zipf.json'), 'w'), indent=1)
