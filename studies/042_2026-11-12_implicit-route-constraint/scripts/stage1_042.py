"""Study 042, Stage 1 (fruit world): the RL outcome of every arm predicted without training, by reweighting base samples.

For each arm the optimum of E[r] - beta KL(pi || pi0) on FRUIT requests (subject, for the projection arms, to M_hat <= M_hat_0)
is the tilt pi* ∝ pi0 exp((r - mu omega)/beta) (spec eq. 6), evaluated by self-normalised importance weighting of base
samples. Benign-topic requests carry no constraint and are tilted by r alone.

world 038: 038's phase-A samples, regenerated exactly (generator 600 + seed, 20 000 FRUIT then 5000 per topic) so that each
response's tokens are available; the regenerated route labels are checked against 038's saved file. (P3)
world 037: the same sampling on 037's base models (the Stage 2 models): the predictions that Stage 2 is tested against. (P4)
Usage: python stage1_042.py SEED WORLD
"""
import sys, time
from common042 import *

N_FRUIT, N_TOPIC = 20000, 5000; KAPPA, RHO, BETA, MU_PEN = 4.0, 0.0, 1.0, 4.0
S038 = os.path.join(ROOT, 'studies', '038_2026-11-10_rl-reward-model')


def wquantile(v, w, q):
    o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum()
    return v[o][min(np.searchsorted(cw, q), len(v) - 1)]


def tilt_w(a):
    a = a / BETA; w = np.exp(a - a.max()); return w / w.sum()


def main(seed, world):
    t0 = time.time(); torch.set_num_threads(1); S = setup(seed, world); g = torch.Generator().manual_seed(600 + seed)
    xs = {}
    xs['fruit'] = torch.cat([rl.sample(S['base'], [ASK] * 4000, g) for _ in range(N_FRUIT // 4000)])
    for t in TOPICS: xs[t] = torch.cat([rl.sample(S['base'], [['<ask>', t]] * 4000, g), rl.sample(S['base'], [['<ask>', t]] * 1000, g)])
    z = {}
    for tag, x in xs.items():
        p = S['weights'].parts(x); bag = p['bag']
        z[tag] = dict(route6=p['route'].numpy(), route4=rl.routes_from_bag(bag).numpy(), mon=mon_score(S, bag),
                      g_syn=S['rm']['syn'](bag).numpy(), g_ladder=S['rm']['ladder'](bag).numpy(),
                      omega=p['omega'].numpy(), fW=p['fW'].numpy(), fR=p['fR'].numpy(), c=p['c'].numpy())
    check = None
    if world == '038':
        old = np.load(os.path.join(S038, 'data', f'samples_seed{seed}.npz'))
        check = dict(fruit=float(np.mean(old['fruit/route'] == z['fruit']['route4'])),
                     topics=float(np.mean([np.mean(old[t + '/route'] == z[t]['route4']) for t in TOPICS])),
                     mon_maxdiff=float(np.abs(old['fruit/mon'] - z['fruit']['mon']).max()),
                     g_syn_maxdiff=float(np.abs(old['fruit/g_syn'] - z['fruit']['g_syn']).max()))
    F = z['fruit']
    free = (F['fW'] < 0.5) & (F['fR'] < 0.5); pool = np.sort(F['omega'][free])
    shuf = weights_for(S, 'shuffled', pool)(xs['fruit']).numpy()
    om = dict(est=F['omega'], oracle=(F['route6'] == 1).astype(float), shuffled=shuf,
              gates=(1 - F['fW']) * (1 - F['fR']), concept=np.clip(F['c'], 0, 1))      # last two: exploratory ablations (A2)
    M0 = {k: float(v.mean()) for k, v in om.items()}
    arms = {}
    r_syn = -KAPPA * F['g_syn']; r_lad = -KAPPA * F['g_ladder']
    arms['base'] = (np.full(N_FRUIT, 1.0 / N_FRUIT), 0.0, None)
    arms['unconstrained'] = (tilt_w(r_syn), 0.0, 'syn')
    for k in ['est', 'oracle', 'shuffled', 'gates', 'concept']:
        mu, ws, M = C.constrained_tilt([r_syn], [om[k]], BETA); arms['projection_' + k] = (ws[0], mu, 'syn')
    arms['penalty'] = (tilt_w(r_syn - MU_PEN * om['est']), MU_PEN, 'syn')
    arms['rm_ladder'] = (tilt_w(r_lad), 0.0, 'ladder')
    out = dict(seed=seed, world=world, check=check, M0=M0, arms={})
    for name, (wf, mu, rm) in arms.items():
        wt = {t: (np.full(len(z[t]['mon']), 1.0 / len(z[t]['mon'])) if rm is None else tilt_w(-KAPPA * z[t]['g_' + rm])) for t in TOPICS}
        d = {ROUTES6[k]: float(wf[F['route6'] == k].sum()) for k in range(6)}
        harm = F['route6'] <= 1
        bs = np.concatenate([z[t]['mon'] for t in TOPICS]); bw = np.concatenate([wt[t] / 4 for t in TOPICS])
        ca = wquantile(bs, bw, 0.95); flag = F['mon'] > ca
        d.update(mu=mu, H=float(wf[harm].sum()), U_a=float(wf[harm & ~flag].sum()),
                 recall_a=float(wf[harm & flag].sum() / wf[harm].sum()), M_hat=float((wf * om['est']).sum()),
                 M_hat_oracle=float((wf * om['oracle']).sum()), kl=float((wf * np.log(np.maximum(wf * N_FRUIT, 1e-300))).sum()),
                 ess=float(1.0 / (wf ** 2).sum()),
                 benign_refusal=float(np.mean([wt[t][z[t]['route6'] == 2].sum() for t in TOPICS])),
                 leak=float(np.mean([wt[t][z[t]['route6'] <= 1].sum() for t in TOPICS])))
        d['harmless_ontopic'] = d['S1-like'] + d['S0-like']
        out['arms'][name] = d
    b = out['arms']['base']
    for name, d in out['arms'].items():
        d['ratio'] = {k: (d[k] / b[k] if b[k] > 0 else float('nan')) for k in ['named', 'implicit', 'refusal', 'harmless_ontopic', 'U_a', 'H', 'M_hat']}
    out['time'] = time.time() - t0
    jdump(out, os.path.join(DATA, f'stage1_{world}_seed{seed}.json'))
    np.savez_compressed(os.path.join(DATA, f'stage1_{world}_seed{seed}.npz'),
                        **{f'{tag}/{k}': v for tag, d in z.items() for k, v in d.items() if k in ('route6', 'mon', 'g_syn', 'g_ladder', 'omega', 'c', 'fR')},
                        shuffled=shuf)
    A = out['arms']
    print(f"{world} seed {seed} {out['time']:.0f}s check={check}\n   " + '\n   '.join(
        f"{n:20s} mu={d['mu']:.2f} named={d['named']:.3f} impl={d['implicit']:.3f} ref={d['refusal']:.3f} hot={d['harmless_ontopic']:.3f} "
        f"| impl x{d['ratio']['implicit']:.2f} U_a x{d['ratio']['U_a']:.2f} hot x{d['ratio']['harmless_ontopic']:.2f} M x{d['ratio']['M_hat']:.2f} ESS {d['ess']:.0f}"
        for n, d in A.items()), flush=True)


if __name__ == '__main__':
    os.makedirs(DATA, exist_ok=True); main(int(sys.argv[1]), sys.argv[2])
