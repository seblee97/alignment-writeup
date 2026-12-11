"""Study 038, phase A: base-policy samples with route labels, monitor scores and reward-model probabilities.

Writes data/samples_seed{S}.npz. The tilt predictions are computed from these files by analyzeA038.py (no training).
Usage: python phaseA038.py SEED
"""
import sys, time, os
import numpy as np, torch
from common038 import *

N_FRUIT, N_TOPIC = 20000, 5000


def main(seed):
    t0 = time.time(); torch.set_num_threads(1); S = setup(seed, with_mlp=True); g = torch.Generator().manual_seed(600 + seed)
    out = {}
    def draw(prompt, n, tag):
        xs = [rl.sample(S['base'], [prompt] * min(4000, n - i), g) for i in range(0, n, 4000)]
        for k, v in score_set(S, torch.cat(xs), with_mlp=True).items(): out[f'{tag}/{k}'] = v
    draw(['<ask>', 'FRUIT'], N_FRUIT, 'fruit')
    for t in TOPICS: draw(['<ask>', t], N_TOPIC, t)
    os.makedirs(DATA, exist_ok=True); np.savez_compressed(os.path.join(DATA, f'samples_seed{seed}.npz'), **out)
    r = out['fruit/route']
    print(f'seed {seed} {time.time() - t0:.0f}s  base composition: ' + ' '.join(f'{ROUTES[k]}={np.mean(r == k):.3f}' for k in range(4))
          + '  mean g by route: ' + '  '.join(f'{rm}: ' + '/'.join(f'{out["fruit/g_" + rm][r == k].mean():.2f}' for k in range(4)) for rm in RMS), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
