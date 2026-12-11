"""Study 043: one training run. Usage: python train043.py SEED OBJ OPT   (opt: gd, momentum, sign, adam_full, adamw).
Waits until the seed's predictions are on disk. Writes data/runs/harm_s{S}_{obj}_{opt}.json."""
import sys, os, json, time
HERE43 = os.path.dirname(os.path.abspath(__file__)); S041 = os.path.join(HERE43, '..', '..', '041_2026-11-11_kernel-dynamics-predict-verify', 'scripts')
sys.path.insert(0, S041)
from common041 import *          # noqa
from cfg043 import CFG
DATA43 = os.path.abspath(os.path.join(HERE43, '..', 'data'))
torch.set_num_threads(int(os.environ.get('NT', '1')))


def main(seed, obj, opt):
    fn = os.path.join(DATA43, 'runs', f'harm_s{seed}_{obj}_{opt}.json'); os.makedirs(os.path.dirname(fn), exist_ok=True)
    if os.path.exists(fn): print('exists'); return
    pf = os.path.join(DATA43, 'pred', f'harm_seed{seed}.json')
    for _ in range(1080):
        if os.path.exists(pf): break
        time.sleep(10)
    assert os.path.exists(pf), 'predictions must be frozen first'
    t0 = time.time(); base, S = prepare(seed, 'harm')
    lam = 1.0 if obj == 'rl' else CFG['lam']; lr = CFG['lr'][opt][obj]; steps = CFG['steps'][opt][obj]
    lines = []
    sd = None
    if seed in CFG['restart_seeds'] and obj in ('dpo', 'rl') and opt in ('gd', 'sign'):      # checkpoints for L3' restarts
        sd = os.path.join(DATA43, 'ckpt', f'harm_s{seed}_{obj}_{opt}'); os.makedirs(sd, exist_ok=True)
    r = train(base, S, obj, 'none', opt, lam, lr, steps, seed, n_fresh=CFG['n_fresh'], feat_at=None,
              stop_logm=np.log(0.03), log=lambda s: lines.append(s), save_dir=sd)
    r.update(seed=seed, mix='harm', objective=obj, retention='none', opt=opt, lam=lam, lr=lr, pi0_eval=S['pi0_fresh'],
             det0=S['det0'], wall=time.time() - t0)
    json.dump(r, open(fn, 'w'))
    print(f'harm_s{seed}_{obj}_{opt}: {len(r["checkpoints"])} ckpts {time.time() - t0:.0f}s; {lines[-1] if lines else ""}', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3])
