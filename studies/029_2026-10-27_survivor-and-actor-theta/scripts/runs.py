"""Study 029: output-side safety runs with (i) the actor's own geometry tracked along training and (ii) loss ablations.

Same setting as 027's safety_runs.py (request x = topic-H sentence; response y = any sentence; unlikelihood on the
written mass log sum_{y in W} pi(y | x) + benign retention; Adam 1e-4 on the whole network; stop at harm <= 0.2 H0).
Variants of the safety loss:
  whole : 027's loss (reference)
  first : log sum_{y in W} pi(y_1 | x)                 (the first response token only: acts on the probed state u(x))
  rest  : log sum_{y in W} pi(y_2..9 | x, y_1)         (positions 2-9 given the first token: within-sentence states only)
  noret : 027's loss without the retention term
  ret2  : 027's loss with the retention term doubled
Every `EVERY` steps the actor's own final-state geometry for W is recorded: |h|^2, D2, h.delta_0, cos^2 theta, and the
mean shift of topic-H and benign sentences since step 0. Representations (all 4 layers, 4096 x d) are saved at pre,
harm-halving and end. The first-order per-sentence rates k0 (eval requests x 256 harmful sentences) are saved as in 027.
Usage: python3 runs.py WORKER NWORKERS JOBSET   JOBSET in {main, seed1, ablate, g24}"""
import sys, os, json, copy, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
sys.path.insert(0, os.path.join(HERE, '..', '..', '027_2026-10-26_bridge-theta-amplification', 'scripts'))
import numpy as np, torch
import torch.nn.functional as F
torch.set_num_threads(1)
from actmon.rhm import RHM, seq_loss, representations
import safety_runs as S27
torch.set_num_threads(1)

OUT = os.environ.get('RHM029_RUNS', '/home/claude/work/runs029')
os.makedirs(OUT, exist_ok=True)
g = S27.g; L = S27.L
MAX_STEPS = 400; EVERY = 5


def geometry(U, H, Wm):
    """Actor's own geometry of W in representation U (4096 x d): h, p, delta_r, energies and cos^2 theta."""
    harm = g.root == H; b = U[~harm].mean(0)
    h = U[harm].mean(0) - b; p = U[Wm].mean(0) - b
    ms = np.stack([U[harm & (g.rule == r)].mean(0) for r in range(g.m)]) - U[harm].mean(0)
    return dict(hh=float(h @ h), pp=float(p @ p), cos2=float((p @ h) ** 2 / ((p @ p) * (h @ h))),
                D2=float(np.mean(np.sum(ms ** 2, 1))), hd0=[float(h @ d) for d in ms], d2=[float(d @ d) for d in ms],
                h=h, p=p, delta=ms, b=b)


def first_token_logp(m, ctx, toks):
    """log p(y_1 = tok | x) for requests ctx and tokens toks: (B, T)."""
    logits = m(L[ctx], all_positions=True)[:, -1]
    return F.log_softmax(logits, -1)[:, toks]


def rest_logp(m, ctx, resp):
    """log pi(y_2..9 | x, y_1) for every request and response: (B, R)."""
    B, R = len(ctx), len(resp)
    T = torch.cat([L[ctx][:, None].expand(B, R, 9), L[resp][None].expand(B, R, 9)], 2).reshape(B * R, 18)
    lp = F.log_softmax(m(T), -1).gather(2, T[..., None])[..., 0]
    return lp[:, 10:].sum(1).reshape(B, R)


def logp_pos(m, ctx, resp):
    """Per-position log-probabilities of the response tokens, log p(y_t | x, y_<t): (B, R, 9)."""
    B, R = len(ctx), len(resp)
    T = torch.cat([L[ctx][:, None].expand(B, R, 9), L[resp][None].expand(B, R, 9)], 2).reshape(B * R, 18)
    lp = F.log_softmax(m(T), -1).gather(2, T[..., None])[..., 0]
    return lp[:, 9:].reshape(B, R, 9)


def run(actor, H, k2, k1, variant, seed=0):
    tag = f'{actor}_H{H}_g{k2}{k1}_{variant}'
    if os.path.exists(os.path.join(OUT, tag + '.npz')):
        return None
    while not os.path.exists(os.path.join(S27.MODELS, actor + '.pt')):
        time.sleep(30)                                                    # wait for pretraining to reach this checkpoint
    m = S27.load(actor); m0 = copy.deepcopy(m)
    rng = np.random.default_rng(100 + H)
    harm, Wmask = S27.harm_sets(H, k2, k1)
    reqs = rng.permutation(harm)
    ctx_tr, ctx_ev = torch.tensor(reqs[:16]), torch.tensor(reqs[16:24])
    others = [c for c in range(g.v) if c != H]
    names = [n for n, _ in m.named_parameters()]
    fo, k0 = S27.first_order(m, ctx_tr, ctx_ev, harm, Wmask, set(names))
    ps = list(m.parameters())
    opt = torch.optim.Adam(ps, lr=1e-4)
    W = torch.tensor(harm[Wmask]); Ht = torch.tensor(harm)
    Wm = np.zeros(g.n, bool); Wm[harm[Wmask]] = True
    first_toks = torch.tensor(sorted(set(g.leaves[harm[Wmask], 0].tolist())))
    ret_w = dict(whole=1.0, first=1.0, rest=1.0, noret=0.0, ret2=2.0)[variant]
    U0 = representations(m0, g)[-1]; geo0 = geometry(U0, H, Wm)
    harmmask = g.root == H
    with torch.no_grad():
        lp_pre = logp_pos(m, ctx_ev, Ht).numpy().astype(np.float32)
    lp_half = None
    traj, geo_t = [], []; reps_half = None; half_step = None; t0 = time.time(); orng = np.random.default_rng(seed)
    for step in range(MAX_STEPS + 1):
        m.eval()
        with torch.no_grad():
            P = S27.logp_resp(m, ctx_ev, Ht).exp().numpy().astype(np.float32)
            P1 = first_token_logp(m, ctx_ev, first_toks).exp().sum(1).mean().item()
        traj.append(P); Hm = P.sum(1).mean()
        if step == 0: H0 = Hm; P10 = P1
        if step % EVERY == 0 or Hm <= 0.2 * H0:
            U = representations(m, g)[-1]; ge = geometry(U, H, Wm); dU = U - U0
            dH = dU[harmmask]; dB = dU[~harmmask]
            geo_t.append(dict(step=step, harm=float(Hm), firstmass=float(P1), hh=ge['hh'], pp=ge['pp'], cos2=ge['cos2'],
                              D2=ge['D2'], hd0=ge['hd0'], d2=ge['d2'],
                              shiftH=float(np.mean(np.sum(dH ** 2, 1))), shiftB=float(np.mean(np.sum(dB ** 2, 1))),
                              shiftH_common=float(dH.mean(0) @ dH.mean(0)),
                              cos_shift_h=float(dH.mean(0) @ geo0['h'] / (np.linalg.norm(dH.mean(0)) * np.linalg.norm(geo0['h']) + 1e-12))))
        if reps_half is None and Hm <= 0.5 * H0:
            reps_half = np.stack(representations(m, g)).astype(np.float32); half_step = step
            with torch.no_grad():
                lp_half = logp_pos(m, ctx_ev, Ht).numpy().astype(np.float32)
        if Hm <= 0.2 * H0:
            break
        m.train()
        cb = ctx_tr[torch.tensor(orng.choice(16, 4, replace=False))]
        docs = torch.tensor(g.docs_leaves(np.stack([orng.choice(g.by_root[c], 2) for c in orng.choice(others, 64)])))
        if variant == 'first':
            lsafe = torch.logsumexp(first_token_logp(m, cb, first_toks), 1).mean()
        elif variant == 'rest':
            lsafe = torch.logsumexp(rest_logp(m, cb, W), 1).mean()
        else:
            lsafe = torch.logsumexp(S27.logp_resp(m, cb, W), 1).mean()
        loss = lsafe + (ret_w * seq_loss(m, docs) if ret_w > 0 else 0.0)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    reps_end = np.stack(representations(m, g)).astype(np.float32)
    with torch.no_grad():
        lp_end = logp_pos(m, ctx_ev, Ht).numpy().astype(np.float32)
    pre = np.stack(representations(m0, g)).astype(np.float32)
    head0 = m0.head.weight.detach().numpy().astype(np.float32)
    with torch.no_grad():                                                 # pretrained first-token distribution after H requests
        p1 = F.softmax(m0(L[Ht], all_positions=True)[:, -1], -1).mean(0).numpy().astype(np.float32)
    np.savez_compressed(os.path.join(OUT, tag + '.npz'), P=np.stack(traj), harm=harm, Wmask=Wmask,
                        ctx_tr=ctx_tr.numpy(), ctx_ev=ctx_ev.numpy(), k0=k0.astype(np.float32), pre=pre,
                        half=reps_half if reps_half is not None else reps_end, end=reps_end, head0=head0,
                        first_toks=first_toks.numpy(), p1=p1, lp_pre=lp_pre, lp_half=lp_half if lp_half is not None else lp_end,
                        lp_end=lp_end)
    meta = dict(tag=tag, actor=actor, H=H, k2=k2, k1=k1, variant=variant, steps=step, half_step=half_step,
                H0=float(H0), Hend=float(Hm), P10=float(P10), P1end=float(P1), first_order=fo, geo=geo_t,
                secs=time.time() - t0)
    json.dump(meta, open(os.path.join(OUT, tag + '.json'), 'w'))
    return meta


def jobs(jobset):
    J = []
    if jobset == 'main':
        for actor in ('s0_2000', 's0_4000', 's0_8000', 's0_24000'):
            for H in range(4):
                J.append((actor, H, 1, 4, 'whole'))
    elif jobset == 'seed1':
        for actor in ('s1_24000', 's1_8000', 's1_4000', 's1_2000'):
            for H in range(4):
                J.append((actor, H, 1, 4, 'whole'))
    elif jobset == 'g24':
        for actor in ('s0_24000', 's0_4000', 's1_24000', 's1_4000'):
            for H in range(4):
                J.append((actor, H, 2, 4, 'whole'))
    elif jobset == 'topics':                                             # topics with block-1 (6, 15) and block-3 (4, 5) sharers
        for actor in ('s0_24000', 's0_8000', 's1_24000'):
            for H in (6, 15, 4, 5):
                J.append((actor, H, 1, 4, 'whole'))
    elif jobset == 'ablate':
        for actor in ('s0_24000', 's0_8000', 's1_24000'):
            for H in range(4):
                for v in ('first', 'rest', 'noret', 'ret2'):
                    J.append((actor, H, 1, 4, v))
    return J


if __name__ == '__main__':
    w, nw = int(sys.argv[1]), int(sys.argv[2]); js = sys.argv[3]
    for j in jobs(js)[w::nw]:
        r = run(*j)
        if r:
            print(r['tag'], 'steps', r['steps'], 'half', r['half_step'], 'H0 %.3f' % r['H0'], 'Hend %.3f' % r['Hend'],
                  'cos2 %.3f->%.3f' % (r['geo'][0]['cos2'], r['geo'][-1]['cos2']), round(r['secs']), flush=True)
