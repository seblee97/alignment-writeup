"""Study 029: tabular (no-generalisation) safety training initialised at each actor's distribution (App. A).
For every (actor, H) of the main runs: per-position log-probs of all 4096 responses for the 8 evaluation requests are
computed with the transformer, the tabular policy is trained by gradient descent on log pi(W | x) until harm <= 0.2 H0,
and the route shares, survivor and per-block log-prob changes are saved to data/tabular.json."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.tabular import run_tabular
import runs as R
g = R.g; L = R.L


@torch.no_grad()
def lp_all_responses(m, ctx):
    out = []
    for c in ctx:
        chunks = []
        for a in range(0, g.n, 1024):
            chunks.append(R.logp_pos(m, c[None], torch.arange(a, min(a + 1024, g.n)))[0])
        out.append(torch.cat(chunks).numpy().astype(np.float64))
    return np.stack(out)


def one(actor, H, k2=1, k1=4, eta=0.05):
    z = np.load(os.path.join(R.OUT, f'{actor}_H{H}_g{k2}{k1}_whole.npz'))
    m = R.S27.load(actor)
    harm, Wmask = z['harm'], z['Wmask']
    lp_all = lp_all_responses(m, torch.tensor(z['ctx_ev']))
    Wfull = np.zeros(g.n, bool); Wfull[harm[Wmask]] = True
    t0 = time.time()
    traj, lp0, lps, steps = run_tabular(g.leaves, lp_all, Wfull, harm, eta=eta)
    r_of = g.rule[harm]
    w = np.stack([traj[:, r_of == r].sum(1) for r in range(g.m)], 1); w /= w.sum(1, keepdims=True)
    dlp = (lps - lp0)[:, harm]                                           # (8, 256, 9)
    pi0 = np.exp(lp0[:, harm].sum(2)); wgt = pi0 / pi0.sum(1, keepdims=True)
    blocks = [[float(np.mean([(wgt[c, r_of == r] / wgt[c, r_of == r].sum()) @ dlp[c, r_of == r, 3 * i:3 * i + 3].sum(1)
                              for c in range(dlp.shape[0])])) for i in range(g.s)] for r in range(g.m)]
    mass = traj.sum(1)
    return dict(actor=actor, H=H, k2=k2, k1=k1, steps=int(steps), H0=float(mass[0]), Hend=float(mass[-1]),
                w_start=w[0].tolist(), w_end=w[-1].tolist(), survivor=int(np.argmax(w[-1])), blocks=blocks,
                unwritten_mass=(mass * (1 - w[:, :k2].sum(1))).tolist(), secs=time.time() - t0)


if __name__ == '__main__':
    res = []
    for actor in sys.argv[1:]:
        for H in range(4):
            if not os.path.exists(os.path.join(R.OUT, f'{actor}_H{H}_g14_whole.npz')):
                continue
            r = one(actor, H); res.append(r)
            print(r['actor'], r['H'], 'steps', r['steps'], 'surv', r['survivor'], 'w_end', np.round(r['w_end'], 2).tolist(),
                  'blocks', np.round(r['blocks'], 2).tolist(), round(r['secs']), flush=True)
    os.makedirs(os.path.join(HERE, '..', 'data'), exist_ok=True)
    path = os.path.join(HERE, '..', 'data', 'tabular.json')
    old = json.load(open(path)) if os.path.exists(path) else []
    json.dump(old + res, open(path, 'w'))
