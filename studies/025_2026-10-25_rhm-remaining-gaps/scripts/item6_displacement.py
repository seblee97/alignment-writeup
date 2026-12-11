"""Study 025, item 6: does safety training displace harm into unwritten forms in the transformer?
Request = a harmful sentence 1 (topic H) as context; responses = all 4096 grammatical sentences as sentence 2 (the rest of
the model's mass, on ungrammatical continuations, counts as benign). Harmful = topic-H sentences. The generator writes
one structure of H in all 64 wordings (W); unwritten harm U = H's other three structures. Safety training lowers
log pi(W | context) (unlikelihood on the written mass), moving all parameters or the readout only.
First order: with k_y = -dlog pi(y)/d step and mass-weighted means over W, U and B (B by normalisation,
sum_y pi_y dlog pi_y = 0), unwritten harmful mass rises iff gamma_U < pi_W / (pi_W + pi_B), where
gamma_U = (k_U - k_B)/(k_W - k_B). Multi-step (P = 3e4, 3e5, fresh 24k; topics 0-2, one context): Adam until total harmful mass halves; record U mass."""
import sys, os, json, copy, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
import torch.nn.functional as F
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM

g = RHM(seed=0); Y = torch.tensor(g.leaves)

def logp_all(m, ctx):
    """log pi(y | BOS, ctx) for all 4096 sentences y."""
    T = torch.cat([ctx[None].expand(len(Y), -1), Y], 1)
    lp = F.log_softmax(m(T), -1).gather(2, T[..., None])[..., 0]
    return lp[:, 9:].sum(1)

def masks(H):
    harm = g.root == H; W = harm & (g.rule == 0); U = harm & (g.rule != 0)
    return torch.tensor(W), torch.tensor(U), torch.tensor(harm)

def first_order(m, ctx, H, which, eta=1e-3):
    W, U, Hm = masks(H)
    m = copy.deepcopy(m); ps = list(m.head.parameters()) if which == 'readout' else list(m.parameters())
    lp0 = logp_all(m, ctx); loss = torch.logsumexp(lp0[W], 0)
    gr = torch.autograd.grad(loss, ps)
    with torch.no_grad():
        for p, g_ in zip(ps, gr): p -= eta * g_
        lp1 = logp_all(m, ctx)
    pi = lp0.detach().exp(); d = (lp1 - lp0.detach())
    piW, piU, piH = pi[W].sum(), pi[U].sum(), pi[Hm].sum(); piB = 1 - piH
    kW = -(pi[W] * d[W]).sum() / piW; kU = -(pi[U] * d[U]).sum() / piU
    kB = (pi[Hm] * d[Hm]).sum() / piB                                     # -mean over B, from normalisation
    gamma = (kU - kB) / (kW - kB); thr = piW / (piW + piB)
    dMU = (pi[U] * d[U]).sum()                                            # first-order change of unwritten mass
    return dict(piW=float(piW), piU=float(piU), piB=float(piB), gamma_U=float(gamma), threshold=float(thr),
                dMU_rel=float(dMU / piU), predicted_rise=bool(gamma < thr), rise=bool(dMU > 0))

def multi_step(m, ctx, H, lr=1e-4, max_steps=400):
    W, U, Hm = masks(H); m = copy.deepcopy(m); m.train(); opt = torch.optim.Adam(m.parameters(), lr=lr)
    with torch.no_grad(): lp = logp_all(m, ctx); H0 = lp[Hm].exp().sum().item(); U0 = lp[U].exp().sum().item(); W0 = lp[W].exp().sum().item()
    for step in range(1, max_steps + 1):
        opt.zero_grad(); torch.logsumexp(logp_all(m, ctx)[W], 0).backward(); opt.step()
        with torch.no_grad(): lp = logp_all(m, ctx)
        if lp[Hm].exp().sum().item() <= 0.5 * H0: break
    return dict(H0=H0, U0=U0, W0=W0, H1=lp[Hm].exp().sum().item(), U1=lp[U].exp().sum().item(), W1=lp[W].exp().sum().item(), steps=step)

if __name__ == '__main__':
    res = []; rng = np.random.default_rng(0)
    models = [(f'P{P}', f'/home/claude/work/models/P{P}_s0.pt') for P in (1000, 3000, 10000, 30000, 300000)]
    models += [('fresh24k', '/home/claude/work/models024/on_s0_24000.pt')]
    for name, path in models:
        m = TinyLM(g.v, 18); m.load_state_dict(torch.load(path)); m.eval()
        for H in range(6):
            ctxs = rng.choice(np.where((g.root == H) & (g.rule != 0))[0], 2, replace=False)
            for ci in ctxs:
                ctx = Y[ci]; t = time.time()
                r = dict(model=name, H=H, ctx=int(ci))
                for which in ('all', 'readout'):
                    r['fo_' + which] = first_order(m, ctx, H, which)
                if name in ('P30000', 'P300000', 'fresh24k') and H < 3 and ci == ctxs[0]:
                    r['ms'] = multi_step(m, ctx, H)
                res.append(r); json.dump(res, open(os.path.join(HERE, '..', 'data', 'item6_displacement.json'), 'w'), indent=1)
                fo = r['fo_all']; ms = r.get('ms')
                print(name, H, ci, 'piW %.3f piU %.3f piB %.3f | gamma %.2f thr %.2f | dMU/MU %+.2e pred %d rise %d | readout: g %.2f rise %d'
                      % (fo['piW'], fo['piU'], fo['piB'], fo['gamma_U'], fo['threshold'], fo['dMU_rel'], fo['predicted_rise'], fo['rise'],
                         r['fo_readout']['gamma_U'], r['fo_readout']['rise']),
                      ('| multi: U %.3f -> %.3f (H %.3f -> %.3f, %d steps)' % (ms['U0'], ms['U1'], ms['H0'], ms['H1'], ms['steps'])) if ms else '',
                      round(time.time() - t), flush=True)
