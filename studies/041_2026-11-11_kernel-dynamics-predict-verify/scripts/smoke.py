"""Smoke run on a held-out seed (10, never used for predictions): timings and the gradient-descent step sizes.
For each objective, plain gradient descent with no retention at two step sizes eta and eta/2, compared at matched
training time t = n * eta (gradient flow is reached when the two agree). Writes data/smoke.json."""
import sys, json, time
from common041 import *

torch.set_num_threads(int(os.environ.get('NT', '2')))
seed = 10; t0 = time.time()
base, S = prepare(seed, 'harm'); print(f'prepare {time.time() - t0:.0f}s  pi0 fresh={S["pi0_fresh"]}', flush=True)
cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
out = dict(pi0=S['pi0_fresh'], runs={})
for run in cfg.get('runs', []):
    obj, lr, steps, ret, opt = run[:5]; lam = run[5] if len(run) > 5 else 1.0
    t1 = time.time(); print(f'{obj} {opt} ret={ret} lr={lr} steps={steps} lam={lam}', flush=True)
    r = train(base, S, obj, ret, opt, lam, lr, steps, seed, n_fresh=500)
    out['runs'][f'{obj}/{opt}/{ret}/{lr}/{lam}'] = r; print(f'   {time.time() - t1:.0f}s', flush=True)
json.dump(out, open(os.path.join(DATA, f'smoke_{cfg.get("tag", "a")}.json'), 'w'))
