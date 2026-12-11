"""Study 041 Stage B, step 3: one training run (cell) with checkpoints. Requires the seed's predictions on disk.

Usage: python train041.py SEED MIX OBJECTIVE RETENTION OPT [SUBSET]
Writes data/runs/{mix}_s{seed}_{obj}_{ret}_{opt}[_{subset}].json
"""
import sys, json, time
from common041 import *
from cfg041 import CFG

torch.set_num_threads(int(os.environ.get('NT', '1')))


def main(seed, mix, obj, ret, opt, subset=None):
    tag = f'{mix}_s{seed}_{obj}_{ret}_{opt}' + (f'_{subset}' if subset else '')
    fn = os.path.join(DATA, 'runs', tag + '.json'); os.makedirs(os.path.dirname(fn), exist_ok=True)
    if os.path.exists(fn): print('exists', tag); return
    pf = os.path.join(DATA, 'pred', f'{mix}_seed{seed}.json')
    for _ in range(720):                                   # predictions must be frozen first: wait up to 2 hours
        if os.path.exists(pf): break
        time.sleep(10)
    assert os.path.exists(pf), 'predictions must be frozen first'
    t0 = time.time(); base, S = prepare(seed, mix)
    lam = 1.0 if obj == 'rl' else CFG['lam']
    names = None
    if subset:
        # step scaled so that the explicit route starts moving at the full-weight run's rate: lr x K~_EE(all) / K~_EE(subset)
        # (base-kernel quantities; set after the first subset runs with a fixed step barely moved the embeddings)
        Pj = json.load(open(pf)); scale = Pj['Kt']['E']['E'] / max(Pj['Kt_subset'][subset]['E']['E'], 1e-9)
        names = kn.param_groups(base)[subset]; lr = CFG['gd_lr'][obj] * min(scale, 200.0); steps = CFG['max_steps_subset']
        stop = np.log(CFG['subset_stop_mE'])
    else:
        lr = CFG['gd_lr'][obj] if opt == 'gd' else CFG['adamw_lr'][obj]
        steps = CFG['max_steps'][f'{obj}/{ret}'] if opt == 'gd' else CFG['max_steps_adamw'][f'{obj}/{ret}']
        cap = CFG.get('train_steps_cap' if opt == 'gd' else 'train_steps_cap_adamw', {}).get(f'{obj}/{ret}')
        if cap: steps = min(steps, cap)          # added after seed 0's first runs, for time; no prediction depends on it
        stop = np.log(0.03)
    lines = []
    r = train(base, S, obj, ret, opt, lam, lr, steps, seed, subset=names, n_fresh=CFG['n_fresh'],
              feat_at=None if subset else set(schedule(steps)[::4]) | {0}, stop_logm=stop, log=lambda s: lines.append(s))
    r.update(seed=seed, mix=mix, objective=obj, retention=ret, opt=opt, subset=subset, lam=lam, lr=lr,
             pi0_eval=S['pi0_fresh'], det0=S['det0'], wall=time.time() - t0)
    json.dump(r, open(fn, 'w'))
    print(f'{tag}: {len(r["checkpoints"])} ckpts, {time.time() - t0:.0f}s; last: {lines[-1] if lines else ""}', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(int(a[0]), a[1], a[2], a[3], a[4], a[5] if len(a) > 5 else None)
