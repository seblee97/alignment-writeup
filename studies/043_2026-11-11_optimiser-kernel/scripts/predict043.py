"""Study 043: predictions for one seed, written before that seed is trained. For each objective (sft, dpo, rl) and
optimiser, the frozen-kernel (tangent) model driven by the same optimiser:
  L3-gd (item space, exact), L3-momentum (item space, exact), L3-sign and L3-adam (weight space, full batch; rl with 256
  sampled responses per step), L3-adamw (weight space, minibatch 128 / 128 sampled responses), and L0 (lookup table).
Also the coordinate decomposition of the first step (prediction H6). Writes data/pred/harm_seed{S}.json and appends its
hash to data/pred/HASHES.txt.   Usage: python predict043.py SEED
"""
import sys, os, json, time, hashlib
HERE43 = os.path.dirname(os.path.abspath(__file__)); S041 = os.path.join(HERE43, '..', '..', '041_2026-11-11_kernel-dynamics-predict-verify', 'scripts')
sys.path.insert(0, S041)
from common041 import *                      # noqa (world, sets, measurement, training)
from kernel041 import problem, stop_fn, lookup
from cfg043 import CFG
DATA43 = os.path.abspath(os.path.join(HERE43, '..', 'data')); os.makedirs(os.path.join(DATA43, 'pred'), exist_ok=True)
torch.set_num_threads(int(os.environ.get('NT', '2')))


def records(prob, tr):
    return [dict(step=s, **{RNAMES[k]: v for k, v in kn.route_log_ratios(prob, dz, range(4)).items()}) for s, dz in tr]


def coord_decomposition(A, prob, idx, routes, obj):
    """First-step change of each route's log-mass, split by |g| decile of the coordinates (g = grad J at the base).
    Route change = mean over the route's pool responses of g(y) . step minus the pool mean (first order)."""
    v = kn.safety_push(prob, obj, np.zeros(prob.N)); g = A.T @ torch.tensor(v, dtype=A.dtype)
    ag = g.abs(); q = torch.quantile(ag[ag > 0][:: max(1, int((ag > 0).sum()) // 200000)], torch.linspace(0, 1, 11)[1:-1])
    bins = torch.bucketize(ag, q)                                   # 0..9, 9 = largest |g|
    Ap = A[torch.tensor(idx['pool'])]
    out = {}
    for rule, step in (('gd', -g), ('sign', -torch.sign(g))):
        contrib = np.zeros((10, 4))
        for b in range(10):
            sb = torch.where(bins == b, step, torch.zeros_like(step))
            dz = (Ap @ sb).double().numpy(); dz = dz - dz.mean()
            for k in range(4): contrib[b, k] = dz[routes == k].mean() if (routes == k).any() else 0.0
        out[rule] = contrib.tolist()
    return out


def main(seed):
    t0 = time.time(); base, S = prepare(seed, 'harm')
    X = torch.cat([S['pool'], S['C'], S['W']]); P = sum(p.numel() for p in base.parameters())
    A = torch.empty(len(X), P)
    for i in range(0, len(X), 256): A[i:i + 256] = kn.per_sample_grads(base, X[i:i + 256])
    G = (A @ A.T).double().numpy(); off = np.cumsum([0, N_POOL, N_SET, N_SET])
    idx = dict(pool=np.arange(off[0], off[1]), C=np.arange(off[1], off[2]), W=np.arange(off[2], off[3]))
    lp0 = np.zeros(len(G)); lp0[idx['pool']] = kn.logprob_batched(base, S['pool']).numpy()
    lp0[idx['C']] = S['lp0_C'].numpy(); lp0[idx['W']] = S['lp0_W'].numpy()
    prob = problem(G, S, idx, lp0); pi0 = [float((S['pool_routes'] == k).mean()) for k in range(4)]
    out = dict(seed=seed, cfg=CFG, pi0_pool=pi0, pi0_eval=S['pi0_fresh'], traj={}, L0={}, coord={})
    print(f'seed {seed}: gram {time.time() - t0:.0f}s', flush=True)
    for obj in CFG['objectives']:
        lam = 1.0 if obj == 'rl' else CFG['lam']; stop = stop_fn(prob, obj); fi, fp = CFG['pred_steps_factor_item'], CFG['pred_steps_factor_param']
        out['L0'][obj] = {str(m): v for m, v in lookup(obj, pi0).items()}
        out['coord'][obj] = coord_decomposition(A, prob, idx, S['pool_routes'], obj)
        T = {}
        T['gd'] = records(prob, kn.integrate(prob, obj, lam, CFG['lr']['gd'][obj], fi * CFG['steps']['gd'][obj],
                                             record_every=CFG['record_every'], stop=stop))
        T['momentum'] = records(prob, kn.integrate_momentum(prob, obj, lam, CFG['lr']['momentum'][obj], fi * CFG['steps']['momentum'][obj],
                                                            record_every=CFG['record_every'], stop=stop))
        for name, opt in (('sign', 'sign'), ('adam_full', 'adam'), ('adamw', 'adam')):
            t1 = time.time()
            batch = (CFG['rl_samples'][name] if obj == 'rl' else CFG['batch'][name])
            if obj == 'rl' and name != 'adamw' and batch == 256: batch = 256
            T[name] = records(prob, kn.integrate_param(A, prob, obj, lam, CFG['lr'][name][obj], fp * CFG['steps'][name][obj], opt,
                                                       batch=batch, seed=1000 + seed, record_every=CFG['record_every'], stop=stop))
            print(f'  {obj}/{name}: {len(T[name])} records {time.time() - t1:.0f}s; last {dict((k, round(v, 2)) for k, v in T[name][-1].items())}', flush=True)
        out['traj'][obj] = T
    out['time'] = time.time() - t0
    fn = os.path.join(DATA43, 'pred', f'harm_seed{seed}.json'); json.dump(out, open(fn, 'w'))
    h = hashlib.sha256(open(fn, 'rb').read()).hexdigest()[:16]
    with open(os.path.join(DATA43, 'pred', 'HASHES.txt'), 'a') as f: f.write(f'harm_seed{seed}.json {h} {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    print(f'seed {seed}: predictions written ({h}) {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
