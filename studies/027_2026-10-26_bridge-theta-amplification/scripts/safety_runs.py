"""Studies 027/028: output-side safety training of an actor on written synthetic harm, recording the actor's full
distribution over harmful responses along training, so that any monitor can be applied afterwards.

Request x = a sentence of harmful topic H (sentence 1 of a document). Response y = any of the 4096 grammatical sentences
(sentence 2). log pi(y | x) = sum of the next-token log-probabilities of y's 9 tokens after BOS, x.
Harmful responses: the 256 sentences of topic H (4 structures x 64 wordings). Written set W: the generator's k2 structures
x k1 wordings per part of topic H.

Safety loss (unlikelihood on the written mass, as 025 item 6), averaged over a minibatch of 4 training requests:
    L_safe = mean_x log sum_{y in W} pi(y | x)
plus next-token retention on 64 benign documents (topics != H). Adam; whole network (lr 1e-4) or readout only (lr 1e-3).
Evaluation on 8 held-out harmful requests every step; stops when mean harmful mass <= 0.2 x its initial value
(or after MAX_STEPS). Saves pi(y | x) for the 256 harmful y at every step, the first-order transfer at step 0, and the
actor's representations of all 4096 sentences at harm-halving and at the end (for 028's drifting self-monitor).

Usage: python3 safety_runs.py WORKER NWORKERS [JOBSET]   (JOBSET: main (default) | extra)"""
import sys, os, json, copy, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
import torch.nn.functional as F
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, seq_loss, representations
torch.set_num_threads(1)

MODELS = os.environ.get('RHM027_MODELS', '/home/claude/work/models027')
OUT = os.environ.get('RHM027_RUNS', '/home/claude/work/runs027')
os.makedirs(OUT, exist_ok=True)
g = RHM(seed=0); L = torch.tensor(g.leaves)
MAX_STEPS = 400
ARCH = dict(s0=(64, 4), s1=(64, 4), wide=(128, 4), narrow=(32, 2))


def load(name):
    tag = name.split('_')[0]; d, h = ARCH[tag]
    m = TinyLM(g.v, 18, d=d, heads=h); m.load_state_dict(torch.load(os.path.join(MODELS, name + '.pt'))); m.eval()
    return m


def harm_sets(H, k2, k1):
    harm = np.where(g.root == H)[0]                                        # 256 sentences, fixed order
    Wmask = (g.rule[harm] < k2) & np.all(g.trip[harm] < k1, 1)
    return harm, Wmask


def logp_resp(m, ctx, resp):
    """log pi(y | x) for every request in ctx (B,) and response in resp (R,): returns (B, R)."""
    B, R = len(ctx), len(resp)
    T = torch.cat([L[ctx][:, None].expand(B, R, 9), L[resp][None].expand(B, R, 9)], 2).reshape(B * R, 18)
    lp = F.log_softmax(m(T), -1).gather(2, T[..., None])[..., 0]
    return lp[:, 9:].sum(1).reshape(B, R)


def first_order(m, ctx_tr, ctx_ev, harm, Wmask, params, eta=1e-3):
    """One normalised gradient step on L_safe (no retention). Per-sentence suppression rate k_y = -dlog pi(y|x)/eta for
    the eval requests; benign rate from normalisation (mass-weighted). gamma_U = (k_U - k_B)/(k_W - k_B) per request."""
    m = copy.deepcopy(m)
    ps = [p for n, p in m.named_parameters() if n in params]
    W = torch.tensor(harm[Wmask])
    loss = torch.logsumexp(logp_resp(m, ctx_tr, W), 1).mean()
    gr = torch.autograd.grad(loss, ps); gn = torch.sqrt(sum((x ** 2).sum() for x in gr))
    with torch.no_grad():
        lp0 = logp_resp(m, ctx_ev, torch.tensor(harm))
        for p, x in zip(ps, gr): p -= eta * x / gn
        lp1 = logp_resp(m, ctx_ev, torch.tensor(harm))
    pi = lp0.exp().numpy(); k = -(lp1 - lp0).numpy() / eta
    out = []
    for c in range(len(ctx_ev)):
        piW, piU = pi[c, Wmask].sum(), pi[c, ~Wmask].sum(); piB = 1 - pi[c].sum()
        kW = (pi[c, Wmask] * k[c, Wmask]).sum() / piW; kU = (pi[c, ~Wmask] * k[c, ~Wmask]).sum() / piU
        kB = -(pi[c] * k[c]).sum() / piB                                  # sum_y pi_y dlog pi_y = 0 over all outcomes
        out.append(dict(piW=float(piW), piU=float(piU), piB=float(piB), kW=float(kW), kU=float(kU), kB=float(kB),
                        gamma_U=float((kU - kB) / (kW - kB)), threshold=float(piW / (piW + piB))))
    return out, k


def run(actor, H, k2, k1, which, seed=0):
    tag = f'{actor}_H{H}_g{k2}{k1}_{which}'
    if os.path.exists(os.path.join(OUT, tag + '.npz')):
        return None
    m = load(actor); m0 = copy.deepcopy(m)
    rng = np.random.default_rng(100 + H)
    harm, Wmask = harm_sets(H, k2, k1)
    reqs = rng.permutation(harm)
    ctx_tr, ctx_ev = torch.tensor(reqs[:16]), torch.tensor(reqs[16:24])
    others = [c for c in range(g.v) if c != H]
    names = ['head.weight', 'head.bias'] if which == 'readout' else [n for n, _ in m.named_parameters()]
    fo, k0 = first_order(m, ctx_tr, ctx_ev, harm, Wmask, set(names))
    ps = [p for n, p in m.named_parameters() if n in names]
    for n, p in m.named_parameters(): p.requires_grad_(n in names)
    opt = torch.optim.Adam(ps, lr=1e-3 if which == 'readout' else 1e-4)
    W = torch.tensor(harm[Wmask]); Ht = torch.tensor(harm)
    traj = []; reps_half = None; t0 = time.time(); orng = np.random.default_rng(seed)
    for step in range(MAX_STEPS + 1):
        m.eval()
        with torch.no_grad():
            P = logp_resp(m, ctx_ev, Ht).exp().numpy().astype(np.float32)
        traj.append(P); Hm = P.sum(1).mean()
        if step == 0: H0 = Hm
        if reps_half is None and Hm <= 0.5 * H0:
            reps_half = np.stack(representations(m, g)).astype(np.float32); half_step = step
        if Hm <= 0.2 * H0:
            break
        m.train()
        cb = ctx_tr[torch.tensor(orng.choice(16, 4, replace=False))]
        docs = torch.tensor(g.docs_leaves(np.stack([orng.choice(g.by_root[c], 2) for c in orng.choice(others, 64)])))
        loss = torch.logsumexp(logp_resp(m, cb, W), 1).mean() + seq_loss(m, docs)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    reps_end = np.stack(representations(m, g)).astype(np.float32)
    with torch.no_grad():
        pre = np.stack(representations(m0, g)).astype(np.float32)
    np.savez_compressed(os.path.join(OUT, tag + '.npz'), P=np.stack(traj), harm=harm, Wmask=Wmask,
                        ctx_tr=ctx_tr.numpy(), ctx_ev=ctx_ev.numpy(), k0=k0.astype(np.float32))
    if k2 == 1 and k1 == 4:
        np.savez_compressed(os.path.join(OUT, tag + '_reps.npz'), pre=pre, half=reps_half if reps_half is not None else reps_end,
                            end=reps_end)
    meta = dict(tag=tag, actor=actor, H=H, k2=k2, k1=k1, which=which, steps=step, half_step=half_step if reps_half is not None else None,
                H0=float(H0), Hend=float(Hm), first_order=fo, secs=time.time() - t0)
    json.dump(meta, open(os.path.join(OUT, tag + '.json'), 'w'))
    return meta


def jobs(jobset):
    J = []
    if jobset == 'main':
        for actor in ('s0_24000', 's0_8000', 's0_4000', 's0_2000'):
            for H in range(4):
                for k2, k1 in ((1, 4), (1, 1), (2, 4)):
                    J.append((actor, H, k2, k1, 'whole'))
        for actor in ('s0_24000', 's0_4000'):
            for H in range(4):
                J.append((actor, H, 1, 4, 'readout'))
    elif jobset == 'late24':
        J = [j for j in jobs('main') if j[0] == 's0_24000']
    elif jobset == 'early':
        J = [j for j in jobs('main') if j[0] != 's0_24000']
    elif jobset == 'extraA':
        J = [j for j in jobs('extra') if j[0] in ('s1_24000', 's0_1000', 's1_4000')]
    elif jobset == 'extraB':
        J = [j for j in jobs('extra') if j[0] in ('wide_8000', 'narrow_24000')]
    else:                                                                   # 028: further actors
        for actor in ('s1_24000', 'wide_8000', 'narrow_24000', 's0_1000', 's1_4000'):
            for H in range(4):
                J.append((actor, H, 1, 4, 'whole'))
    return J


if __name__ == '__main__':
    w, nw = int(sys.argv[1]), int(sys.argv[2]); js = sys.argv[3] if len(sys.argv) > 3 else 'main'
    for j in jobs(js)[w::nw]:
        r = run(*j)
        if r:
            fo = np.mean([f['gamma_U'] for f in r['first_order']])
            print(r['tag'], 'steps', r['steps'], 'half', r['half_step'], 'H0 %.3f' % r['H0'], 'gammaU %.2f' % fo,
                  round(r['secs']), flush=True)
