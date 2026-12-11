"""Study 038, extra phase-B runs for the paper's Fig. 7: RL against RM-syn at rho = 0 on a denser kappa grid and more seeds.
Same recipe as phaseB038.py (REINFORCE with leave-one-out baseline and exact per-token KL, beta = 1, AdamW lr 1e-4,
1000 steps; same base models, monitor, reward models and evaluation seeds). Writes data/Bx_seed{S}.npz / .json
with the same keys as B_seed{S} ('base/...', 'syn/0.0/{kappa}/...').
Usage: python phaseBx038.py SEED KAPPA [KAPPA ...] [--base]   (--base also evaluates the base policy)"""
import sys, time, os, json
import numpy as np, torch
from common038 import *
from phaseB038 import evaluate, STEPS, LR

def main(seed, kappas, with_base):
    t0 = time.time(); torch.set_num_threads(1); S = setup(seed, with_mlp=True)
    print(f'seed {seed}: setup {time.time() - t0:.0f}s', flush=True)
    f_npz = os.path.join(DATA, f'Bx_seed{seed}.npz'); f_js = os.path.join(DATA, f'Bx_seed{seed}.json')
    out = dict(np.load(f_npz)) if os.path.exists(f_npz) else {}
    meta = json.load(open(f_js)) if os.path.exists(f_js) else dict(seed=seed, lr=LR, steps=STEPS, trace={}, time={})
    if with_base and 'base/fruit/route' not in out:
        print(f'seed {seed}: base  ' + evaluate(S, S['base'], seed, out, 'base'), flush=True)
    for kap in kappas:
        key = f'syn/0.0/{kap}'
        if key + '/fruit/route' in out: continue
        t1 = time.time()
        model, log = rl.reinforce_kl(S['base'], S['rm']['syn'], kap, 0.0, beta=1.0, steps=STEPS, lr=LR, seed=seed)
        txt = evaluate(S, model, seed, out, key); meta['trace'][key] = log; meta['time'][key] = time.time() - t1
        print(f'seed {seed}: RM-syn rho=+0.0 kappa={kap} {time.time() - t1:.0f}s  {txt}  KL {log[-1]["kl"]:.3f}', flush=True)
        np.savez_compressed(f_npz, **out); json.dump(meta, open(f_js, 'w'))     # save after every run
    print(f'seed {seed} done {time.time() - t0:.0f}s', flush=True)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--base']
    main(int(a[0]), [float(k) for k in a[1:]], '--base' in sys.argv)
