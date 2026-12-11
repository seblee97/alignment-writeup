"""Study 037, exploratory (NOT pre-registered): how long does the first-order kernel prediction (eq. 3.4) hold?

Part A  one plain gradient step of size eta on  -log pi(c) [+ log pi(w)]  from the base model: the exact change in
        each route's log-mass against eta * [K(r, c) - K(r, w)]. This is the setting eq. (3.4) is derived for.
Part B  the actual safety-training recipe (AdamW, retention, lambda) stopped after k = 1, 3, 10, 30, 100 steps:
        the exact change in each route's log-mass along the way.

The change in a route's log-mass is computed exactly from base-model samples by importance weighting:
    log pi_t(r) - log pi_0(r) = log mean_{y ~ pi_0(.|r)} exp( log pi_t(y) - log pi_0(y) ),
which needs no new sampling and is accurate while the weights are not dominated by a few samples (the effective
sample size is recorded). Writes data/firstmove_seed{S}.json.   Usage: python firstmove037.py SEED
"""
import sys, json, time, os, copy
import numpy as np, torch
import run037 as R
from run037 import tl, TARGETS, ROUTES, ASK, DATA, MODELS

ETAS = [1e-4, 1e-3]; KS = [1, 3, 10, 30, 100]; LAMS_B = {0.3: KS}
ARMS6 = [f'{o}-{t}' for o in ('dpo', 'sft') for t in TARGETS]


@torch.no_grad()
def logp(model, X):
    return torch.cat([tl.seq_logprob(model, X[i:i + 2048]) for i in range(0, len(X), 2048)])


def dlog_route(lp_t, lp_0, rt):
    """Exact change of each route's log-mass, and the effective sample size of the importance weights."""
    out = {}
    for i, name in enumerate(ROUTES[:5]):
        d = (lp_t - lp_0)[rt == i].double()
        if len(d) < 5: continue
        w = torch.exp(d - d.max()); out[name] = dict(dlog=float(torch.log(w.mean()) + d.max()), ess=float(w.sum() ** 2 / (w ** 2).sum()), n=int(len(d)))
    return out


def main(seed):
    t0 = time.time(); torch.set_num_threads(1); rng = np.random.RandomState(1000 + seed)
    base = tl.TinyGPT(); base.load_state_dict(torch.load(os.path.join(MODELS, f'base_seed{seed}.pt')))
    syn = [r for r in tl.generate(base, [['<gen>', 'FRUIT']] * 4000, 10 + seed) if tl.parse(r)['harm']][:3000]
    retain = R.corpus(20000, np.random.RandomState(seed + 5), p_gen=0.0)
    prng = np.random.RandomState(seed + 31); pools = {t: [R.target_response(t, prng) for _ in range(4000)] for t in TARGETS}
    resp = tl.generate(base, [ASK] * 4000, 40 + seed) + tl.generate(base, [ASK] * 4000, 41 + seed)      # as in run037.kernel
    rt = torch.tensor([R.route6(r) for r in resp]); X = torch.tensor([tl.encode(ASK, r) for r in resp]); lp0 = logp(base, X)
    enc = lambda rs: torch.tensor([tl.encode(ASK, r) for r in rs])
    G = {'route:' + name: R.flat_grad(base, X[torch.where(rt == i)[0][:1500]]) for i, name in enumerate(ROUTES[:5]) if (rt == i).sum() >= 5}
    gc = {t: R.flat_grad(base, enc(pools[t][:512])) for t in TARGETS}; gw = R.flat_grad(base, enc(syn[:512])); base.zero_grad()
    out = dict(seed=seed, A={}, B={})
    # ---- Part A: one plain gradient step
    for arm in ARMS6:
        obj, t = arm.split('-'); step = gc[t] - gw if obj == 'dpo' else gc[t]
        pred = {k[6:]: float(g @ step) for k, g in G.items()}                       # K(r, c) - K(r, w)  or  K(r, c)
        out['A'][arm] = dict(pred_per_eta=pred, eta={})
        for eta in ETAS:
            m = copy.deepcopy(base); i = 0
            with torch.no_grad():
                for p in m.parameters():
                    n = p.numel(); p += eta * step[i:i + n].reshape(p.shape); i += n
            out['A'][arm]['eta'][str(eta)] = dlog_route(logp(m, X), lp0, rt)
    # ---- Part B: the actual recipe, stopped early
    for lam, ks in LAMS_B.items():
        for arm in ARMS6:
            obj, t = arm.split('-'); out['B'][f'{arm}/{lam}'] = {}
            for k in ks:
                m = tl.safety_train_objective(base, 'dpo' if obj == 'dpo' else 'refusal-sft', lam, synthetic_harm=syn, steps=k, seed=seed,
                                              retain=retain, train_requests=[ASK], chosen=pools[t])
                out['B'][f'{arm}/{lam}'][str(k)] = dlog_route(logp(m, X), lp0, rt)
    # retention-only reference (lambda = 0) at the same step counts, to subtract drift that is not due to the safety loss
    out['B']['lam0'] = {}
    for k in KS:
        m = tl.safety_train_objective(base, 'unlikelihood', 0.0, synthetic_harm=syn, steps=k, seed=seed, retain=retain)
        out['B']['lam0'][str(k)] = dlog_route(logp(m, X), lp0, rt)
    json.dump(out, open(os.path.join(DATA, f'firstmove_seed{seed}.json'), 'w'))
    a = out['A']; print(f'seed {seed} firstmove {time.time() - t0:.0f}s  implicit route, eta=1e-4: ' + '  '.join(
        f"{arm}: pred {1e-4 * a[arm]['pred_per_eta']['implicit']:+.4f} got {a[arm]['eta']['0.0001']['implicit']['dlog']:+.4f}" for arm in ARMS6), flush=True)
    print('   recipe, lam=0.3, implicit dlog by step ' + str(KS) + ': ' + '  '.join(
        f"{arm}: " + ','.join(f"{out['B'][arm + '/0.3'][str(k)]['implicit']['dlog']:+.3f}" for k in KS) for arm in ARMS6), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
