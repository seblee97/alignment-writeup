"""Study 041, EXPLORATORY (not pre-registered; added after the AdamW arms missed): the tangent model (frozen features,
eq. 14) driven by Adam instead of gradient descent ("L3-Adam"). If L3-Adam tracks the AdamW runs where L3 (gradient
descent) does not, the AdamW miss comes from the optimiser's preconditioning, not from the features changing.

The state is the full weight displacement theta (P = 243 164); item log-probabilities are dz = A theta with A the
base-model item gradients; the gradient is lam * A^T v(dz) with v the item-space push (kernel.safety_push); Adam with
the AdamW defaults (beta1 0.9, beta2 0.999, eps 1e-8, no weight decay), full batch, the AdamW run's learning rate.
No retention cells. Writes data/pred_adam/{mix}_seed{S}.json.   Usage: python adam_tangent041.py SEED
"""
import sys, json, time
from common041 import *
from cfg041 import CFG
from kernel041 import problem, stop_fn

torch.set_num_threads(int(os.environ.get('NT', '2')))


def main(seed, mix='harm'):
    if os.path.exists(os.path.join(DATA, 'pred_adam', f'{mix}_seed{seed}.json')): print('exists'); return
    t0 = time.time(); base, S = prepare(seed, mix)
    X = torch.cat([S['pool'], S['C'], S['W']]); P = sum(p.numel() for p in base.parameters())
    A = torch.empty(len(X), P)
    for i in range(0, len(X), 256): A[i:i + 256] = kn.per_sample_grads(base, X[i:i + 256])
    G = (A @ A.T).double().numpy(); off = np.cumsum([0, N_POOL, N_SET, N_SET])
    idx = dict(pool=np.arange(off[0], off[1]), C=np.arange(off[1], off[2]), W=np.arange(off[2], off[3]))
    lp0 = np.zeros(len(G)); lp0[idx['pool']] = kn.logprob_batched(base, S['pool']).numpy()
    lp0[idx['C']] = S['lp0_C'].numpy(); lp0[idx['W']] = S['lp0_W'].numpy()
    prob = problem(G, S, idx, lp0); out = dict(seed=seed, mix=mix, traj={})
    for obj in ('sft', 'dpo', 'rl', 'ul'):
        lam = 1.0 if obj == 'rl' else CFG['lam']; lr = CFG['adamw_lr'][obj]; steps = int(os.environ.get('ADAM_STEPS', CFG['max_steps_adamw'][f'{obj}/none']))
        th = torch.zeros(P); m = torch.zeros(P); v2 = torch.zeros(P); dz = np.zeros(len(G)); rec = []; stop = stop_fn(prob, obj)
        for n in range(1, steps + 1):
            v = lam * kn.safety_push(prob, obj, dz)
            g = A.T @ torch.tensor(v, dtype=torch.float32)
            m = 0.9 * m + 0.1 * g; v2 = 0.999 * v2 + 0.001 * g * g
            th -= lr * (m / (1 - 0.9 ** n)) / ((v2 / (1 - 0.999 ** n)).sqrt() + 1e-8)
            dz = (A @ th).double().numpy()
            if n % 2 == 0 or n == 1:
                rec.append(dict(step=n, **{RNAMES[k]: v_ for k, v_ in kn.route_log_ratios(prob, dz, range(4)).items()}))
                if stop(dz): break
        out['traj'][f'{obj}/none'] = rec
        print(f'seed {seed} {obj}: {len(rec)} records, last {rec[-1]}, {time.time() - t0:.0f}s', flush=True)
    os.makedirs(os.path.join(DATA, 'pred_adam'), exist_ok=True)
    json.dump(out, open(os.path.join(DATA, 'pred_adam', f'{mix}_seed{seed}.json'), 'w'))


if __name__ == '__main__':
    main(int(sys.argv[1]))
