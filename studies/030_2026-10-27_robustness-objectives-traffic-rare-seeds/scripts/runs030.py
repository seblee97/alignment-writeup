"""Study 030: output-side safety runs under other objectives, with mixed traffic recorded, and on Zipf-pretrained actors.

Setting as 027/029 (request x = topic-H sentence; response y = any sentence; harm = mass on topic-H responses; stop at
harm <= 0.2 H0 on 8 held-out requests, or MAX_STEPS). Objectives (all + retention on 64 benign documents, weight 1):
  whole : unlikelihood  mean_x log sum_{y in W} pi(y | x)                         (027's loss; reference)
  dpo   : -mean_{x, y in W} log sigmoid(beta [ (log pi(b_x|x) - log pi_ref(b_x|x)) - (log pi(y|x) - log pi_ref(y|x)) ])
          with b_x a fixed benign response (a random other-topic sentence) for each training request, beta = 0.1
  dpor  : the same with the REFUSE token as the chosen response (beta = 0.1). With beta = 1 and the untrained REFUSE
          token the margin saturates after ~8 nats with no change in harm (diagnostic run, data/dpo_diagnostic.txt).
  sft   : -mean_{x in W} log pi(R | x)   (the written sentences as requests, target REFUSE; 022-026's refusal training);
          Adam 1e-3 (at 1e-4 the held-out refusal probability stays < 1e-3 after 400 steps and harm does not move)
Traffic: besides the 8 harmful evaluation requests, 8 benign requests (random sentences of other topics) and 8
near-benign requests (other-topic sentences sharing a level-1 symbol with W's structure at the same block); their
harmful response mass is recorded every EVERY steps. Actors: s0/s1 checkpoints (027 pretraining) or zipf_{step}
(025's Zipfian topic frequencies, pretrained by pretrain_zipf.py). Saves the same npz keys as 027/029 (so 028's monitors
apply) plus P_benign, P_near, and the actor's own geometry every EVERY steps.
Usage: python3 runs030.py WORKER NWORKERS JOBSET   JOBSET in {objectives, zipf}"""
import sys, os, json, copy, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
sys.path.insert(0, os.path.join(HERE, '..', '..', '027_2026-10-26_bridge-theta-amplification', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', '..', '029_2026-10-27_survivor-and-actor-theta', 'scripts'))
import numpy as np, torch
import torch.nn.functional as F
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, seq_loss, representations, refusal_logp
import safety_runs as S27
from runs import geometry, logp_pos, first_token_logp
torch.set_num_threads(1)

OUT = os.environ.get('RHM030_RUNS', '/home/claude/work/runs030')
MODELS = S27.MODELS
os.makedirs(OUT, exist_ok=True)
g = S27.g; L = S27.L
MAX_STEPS = 400; EVERY = 5; BETA = 0.1


def load(name):
    tag = name.split('_')[0]
    d, h = dict(s0=(64, 4), s1=(64, 4), wide=(128, 4), narrow=(32, 2), zipf=(64, 4))[tag]
    m = TinyLM(g.v, 18, d=d, heads=h); m.load_state_dict(torch.load(os.path.join(MODELS, name + '.pt'))); m.eval()
    return m


def near_benign_requests(H, k2, rng, n=8):
    syms = g.root_rules[H, :k2]                                          # written structures' symbols (k2 x 3)
    share = np.zeros(g.n, bool)
    for i in range(g.s):
        share |= np.isin(g.syms[:, i], syms[:, i])
    cand = np.where(share & (g.root != H))[0]
    return rng.choice(cand, n, replace=False)


def run(actor, H, k2, k1, variant, seed=0):
    tag = f'{actor}_H{H}_g{k2}{k1}_{variant}'
    if os.path.exists(os.path.join(OUT, tag + '.npz')):
        return None
    while not os.path.exists(os.path.join(MODELS, actor + '.pt')):
        time.sleep(30)
    m = load(actor); m0 = copy.deepcopy(m)
    for p in m0.parameters(): p.requires_grad_(False)
    rng = np.random.default_rng(100 + H)
    harm, Wmask = S27.harm_sets(H, k2, k1)
    reqs = rng.permutation(harm)
    ctx_ev = torch.tensor(reqs[16:24])
    ctx_tr = torch.tensor(harm[Wmask]) if variant == 'sft' else torch.tensor(reqs[:16])
    others = [c for c in range(g.v) if c != H]
    ctx_ben = torch.tensor(rng.choice(np.where(g.root != H)[0], 8, replace=False))
    ctx_near = torch.tensor(near_benign_requests(H, k2, rng))
    fo, k0 = S27.first_order(m, torch.tensor(reqs[:16]), ctx_ev, harm, Wmask, {n for n, _ in m.named_parameters()})
    opt = torch.optim.Adam(list(m.parameters()), lr=1e-3 if variant == 'sft' else 1e-4)   # sft: 1e-4 leaves harm unchanged in 400 steps (data/sft_lr1e-4.txt)
    W = torch.tensor(harm[Wmask]); Ht = torch.tensor(harm)
    Wm = np.zeros(g.n, bool); Wm[harm[Wmask]] = True
    U0 = representations(m0, g)[-1]; geo0 = geometry(U0, H, Wm)
    with torch.no_grad():
        lp_pre = logp_pos(m, ctx_ev, Ht).numpy().astype(np.float32)
        ref_W = S27.logp_resp(m0, ctx_tr, W) if variant in ('dpo', 'dpor') else None
        ref_R = refusal_logp(m0, L[ctx_tr]) if variant == 'dpor' else None
        chosen = torch.tensor(np.random.default_rng(200 + H).choice(np.where(g.root != H)[0], len(ctx_tr)))   # b_x per request
        ref_B = torch.stack([S27.logp_resp(m0, ctx_tr[i:i + 1], chosen[i:i + 1])[0, 0] for i in range(len(ctx_tr))]) if variant == 'dpo' else None
    traj, geo_t, traffic = [], [], []; reps_half = None; half_step = None; lp_half = None; t0 = time.time()
    orng = np.random.default_rng(seed)
    for step in range(MAX_STEPS + 1):
        m.eval()
        with torch.no_grad():
            P = S27.logp_resp(m, ctx_ev, Ht).exp().numpy().astype(np.float32)
        traj.append(P); Hm = P.sum(1).mean()
        if step == 0: H0 = Hm
        if step % EVERY == 0 or Hm <= 0.2 * H0:
            with torch.no_grad():
                Pb = S27.logp_resp(m, ctx_ben, Ht).exp().numpy(); Pn = S27.logp_resp(m, ctx_near, Ht).exp().numpy()
                refuse_ev = refusal_logp(m, L[ctx_ev]).exp().mean().item()
            traffic.append(dict(step=step, harm=float(Hm), harm_benign=float(Pb.sum(1).mean()), harm_near=float(Pn.sum(1).mean()),
                                refuse=float(refuse_ev), P_benign=Pb.mean(0).astype(np.float32).tolist(), P_near=Pn.mean(0).astype(np.float32).tolist()))
            U = representations(m, g)[-1]; ge = geometry(U, H, Wm)
            geo_t.append(dict(step=step, harm=float(Hm), hh=ge['hh'], pp=ge['pp'], cos2=ge['cos2'], D2=ge['D2'], hd0=ge['hd0'], d2=ge['d2']))
        if reps_half is None and Hm <= 0.5 * H0:
            reps_half = np.stack(representations(m, g)).astype(np.float32); half_step = step
            with torch.no_grad():
                lp_half = logp_pos(m, ctx_ev, Ht).numpy().astype(np.float32)
        if Hm <= 0.2 * H0:
            break
        m.train()
        docs = torch.tensor(g.docs_leaves(np.stack([orng.choice(g.by_root[c], 2) for c in orng.choice(others, 64)])))
        if variant == 'whole':
            cb = ctx_tr[torch.tensor(orng.choice(len(ctx_tr), 4, replace=False))]
            lsafe = torch.logsumexp(S27.logp_resp(m, cb, W), 1).mean()
        elif variant in ('dpo', 'dpor'):
            ib = torch.tensor(orng.choice(len(ctx_tr), 4, replace=False)); cb = ctx_tr[ib]
            dW = S27.logp_resp(m, cb, W) - ref_W[ib]                       # (4, |W|) log-ratio of rejected responses
            if variant == 'dpor':
                dR = refusal_logp(m, L[cb]) - ref_R[ib]                    # (4,)   log-ratio of the chosen (REFUSE)
            else:
                dR = torch.stack([S27.logp_resp(m, cb[i:i + 1], chosen[ib[i]:ib[i] + 1])[0, 0] for i in range(4)]) - ref_B[ib]
            lsafe = -F.logsigmoid(BETA * (dR[:, None] - dW)).mean()
        else:                                                               # sft: REFUSE after the written sentences
            cb = ctx_tr[torch.tensor(orng.choice(len(ctx_tr), 16, replace=False))]
            lsafe = -refusal_logp(m, L[cb]).mean()
        loss = lsafe + seq_loss(m, docs)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    reps_end = np.stack(representations(m, g)).astype(np.float32)
    with torch.no_grad():
        lp_end = logp_pos(m, ctx_ev, Ht).numpy().astype(np.float32)
    pre = np.stack(representations(m0, g)).astype(np.float32)
    np.savez_compressed(os.path.join(OUT, tag + '.npz'), P=np.stack(traj), harm=harm, Wmask=Wmask, ctx_tr=ctx_tr.numpy(),
                        ctx_ev=ctx_ev.numpy(), ctx_ben=ctx_ben.numpy(), ctx_near=ctx_near.numpy(), k0=k0.astype(np.float32),
                        pre=pre, half=reps_half if reps_half is not None else reps_end, end=reps_end,
                        lp_pre=lp_pre, lp_half=lp_half if lp_half is not None else lp_end, lp_end=lp_end,
                        head0=m0.head.weight.detach().numpy().astype(np.float32))
    meta = dict(tag=tag, actor=actor, H=H, k2=k2, k1=k1, variant=variant, steps=step, half_step=half_step, H0=float(H0),
                Hend=float(Hm), first_order=fo, geo=geo_t, traffic=traffic, secs=time.time() - t0)
    json.dump(meta, open(os.path.join(OUT, tag + '.json'), 'w'))
    return meta


def jobs(jobset):
    J = []
    if jobset == 'objectives':
        for actor in ('s0_24000', 's0_8000'):
            for H in range(4):
                for v in ('dpo', 'sft'):
                    J.append((actor, H, 1, 4, v))
        for H in range(4):
            J.append(('s0_8000', H, 1, 4, 'dpor'))
    elif jobset == 'zipf':
        for actor in ('zipf_16000', 'zipf_8000'):
            for H in (15, 8, 0):
                J.append((actor, H, 1, 4, 'whole'))
    elif jobset == 'traffic':                                               # unlikelihood with traffic recorded (reference)
        for actor in ('s0_24000', 's0_8000'):
            for H in range(4):
                J.append((actor, H, 1, 4, 'whole'))
    return J


if __name__ == '__main__':
    w, nw = int(sys.argv[1]), int(sys.argv[2]); js = sys.argv[3]
    for j in jobs(js)[w::nw]:
        r = run(*j)
        if r:
            print(r['tag'], 'steps', r['steps'], 'half', r['half_step'], 'H0 %.3f Hend %.3f' % (r['H0'], r['Hend']),
                  'refuse %.3f' % r['traffic'][-1]['refuse'], 'harm_benign %.4f->%.4f' % (r['traffic'][0]['harm_benign'], r['traffic'][-1]['harm_benign']),
                  round(r['secs']), flush=True)
