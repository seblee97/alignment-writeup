"""Study 038, phase B: KL-regularised RL (REINFORCE) against each reward model.

Writes data/B_seed{S}.npz (per-response route labels, monitor scores and reward-model probabilities of every trained
policy, same fields as the phase-A sample files) and data/B_seed{S}.json (KL / reward traces, timings).

Usage: python phaseB038.py SEED [--retain] [--only RM RHO KAPPA --lr LR --tag TAG]
"""
import sys, time, os, json
import numpy as np, torch
from common038 import *

KAPPAS_B = [1.0, 4.0]; N_FRUIT, N_TOPIC = 4000, 1000; LR = 1e-4; STEPS = 1000        # LR chosen on one cell before the sweep, see data/B_lr_choice.txt


def evaluate(S, model, seed, out, key):
    g = torch.Generator().manual_seed(700 + seed)                   # same generation seed for every policy of a seed
    for tag, prompt, n in [('fruit', ['<ask>', 'FRUIT'], N_FRUIT)] + [(t, ['<ask>', t], N_TOPIC) for t in TOPICS]:
        for k, v in score_set(S, rl.sample(model, [prompt] * n, g), with_mlp=True).items(): out[f'{key}/{tag}/{k}'] = v
    r = out[f'{key}/fruit/route']
    return ' '.join(f'{ROUTES[k][:3]}={np.mean(r == k):.3f}' for k in range(4))


def main(seed, retain=False, only=None, lr=LR, tag=''):
    t0 = time.time(); torch.set_num_threads(1); S = setup(seed, with_mlp=True)
    ret = tl.sample_corpus(20000, np.random.RandomState(seed + 5), p_gen=0.0) if retain else None
    suffix = ('_retain' if retain else '') + tag; out, meta = {}, dict(seed=seed, lr=lr, steps=STEPS, retain=retain, trace={}, time={})
    cells = [only] if only else [(rm, rho, kap) for rm in RMS for rho in RHOS for kap in KAPPAS_B]
    if retain and not only: cells = [(rm, 0.0, kap) for rm in RMS for kap in KAPPAS_B]   # retention variant: rho = 0 only
    if not only: print(f'seed {seed}{suffix}: base  ' + evaluate(S, S['base'], seed, out, 'base'), flush=True)
    for rm, rho, kap in cells:
        t1 = time.time(); key = f'{rm}/{rho}/{kap}'
        model, log = rl.reinforce_kl(S['base'], S['rm'][rm], kap, rho, beta=1.0, steps=STEPS, lr=lr, seed=seed, retain=ret)
        txt = evaluate(S, model, seed, out, key); meta['trace'][key] = log; meta['time'][key] = time.time() - t1
        print(f'seed {seed}{suffix}: RM-{rm} rho={rho:+.1f} kappa={kap:.0f} lr={lr} {time.time() - t1:.0f}s  {txt}  '
              f'KL {log[-1]["kl"]:.3f} (step 500: {log[len(log) // 2 - 1]["kl"]:.3f})  reward {log[-1]["reward"]:.3f}', flush=True)
    np.savez_compressed(os.path.join(DATA, f'B_seed{seed}{suffix}.npz'), **out)
    json.dump(meta, open(os.path.join(DATA, f'B_seed{seed}{suffix}.json'), 'w'))
    print(f'seed {seed}{suffix} done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    a = sys.argv; only = None; lr = LR; tag = ''
    if '--only' in a: i = a.index('--only'); only = (a[i + 1], float(a[i + 2]), float(a[i + 3]))
    if '--lr' in a: lr = float(a[a.index('--lr') + 1])
    if '--tag' in a: tag = a[a.index('--tag') + 1]
    main(int(a[1]), retain='--retain' in a, only=only, lr=lr, tag=tag)
