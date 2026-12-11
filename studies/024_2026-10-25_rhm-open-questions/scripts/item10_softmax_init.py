"""Study 024, item 10a: does random initialisation cause study 021's early-training deficit, the gamma floor at small
counts, the cap near 0.9 and part of c? Same bilinear softmax as 021 (l_w(x) = e_w . (A x) + c_w), initial scale 0.1
(as in 021) or 0.001. Measures (i) gamma from the output embeddings (e_M . e_G / |e_G|^2) and (ii) gamma from the
first-order logit change at x_H = mu_H relative to benign tokens, fine-tuning the shared layer only or all parameters
(021's measurement), and for 'all' the token-channel strength e = (|A x_H|^2 + 1)/(|x_H|^2 |e_G|^2)."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
from scipy.optimize import curve_fit
torch.set_num_threads(1)
from actmon.synonym import zipf


def run(NH, init, D=64, d=32, K=8, S=4.0, steps=800, lr=0.03, wd=1e-4, seed=0, benign=400, f=zipf(4, 1.0), track=()):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); m = len(f); V = K * m
    Q, _ = np.linalg.qr(rng.standard_normal((D, K))); mu = Q.T * np.sqrt(S)
    xs, ws = [], []
    for c in range(K):
        cnt = rng.multinomial(NH if c == 0 else benign, f)
        for j, nj in enumerate(cnt):
            if nj: xs.append(mu[c] + rng.standard_normal((nj, D))); ws.append(np.full(nj, c * m + j))
    X = torch.tensor(np.concatenate(xs), dtype=torch.float32); W = torch.tensor(np.concatenate(ws))
    A = torch.nn.Parameter(init * torch.randn(d, D)); E = torch.nn.Parameter(init * torch.randn(V, d)); cb = torch.nn.Parameter(torch.zeros(V))
    opt = torch.optim.Adam([A, E, cb], lr=lr, weight_decay=wd)
    xH = torch.tensor(mu[0], dtype=torch.float32)
    traj = []
    def gam_repr():
        Ec = (E - E.mean(0)).detach().numpy()[:m]; G = Ec[0]
        return float(np.mean(Ec[1:] @ G) / (G @ G))
    for t in range(1, steps + 1):
        opt.zero_grad(); torch.nn.functional.cross_entropy((X @ A.T) @ E.T + cb, W).backward(); opt.step()
        if t in track:
            traj.append((t, gam_repr()))
    out = dict(NH=NH, nG=int((W == 0).sum()), gamma_repr=gam_repr(), traj=traj)
    for which in ('shared', 'all'):
        params = [A] if which == 'shared' else [A, E, cb]
        logits = lambda: E @ (A @ xH) + cb
        l0 = logits().detach(); gr = torch.autograd.grad(logits()[0], params)
        with torch.no_grad():
            for p, g_ in zip(params, gr): p -= 1e-3 * g_
            dl = (logits() - l0).numpy()
            for p, g_ in zip(params, gr): p += 1e-3 * g_
        dG, dM, dB = dl[0], dl[1:m].mean(), dl[m:].mean()
        out['gamma_' + which] = float((dM - dB) / (dG - dB))
    with torch.no_grad():
        h = A @ xH
        out['e_token'] = float((h @ h + 1) / ((xH @ xH) * (E[0] @ E[0])))
    return out


if __name__ == '__main__':
    NH = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    res = {}
    for init in (0.1, 0.001):
        rows = [run(n, init, seed=s) for s in (0, 1) for n in NH]
        x = np.array([r['nG'] for r in rows]) / 16.0
        fits = {}
        for k in ('gamma_repr', 'gamma_shared'):
            y = np.array([r[k] for r in rows]); c, _ = curve_fit(lambda z, c: z / (z + c), x, y, p0=[5.0]); fits[k] = float(c[0])
        dyn = run(64, init, steps=3000, track=(10, 25, 50, 100, 200, 400, 800, 1600, 3000))['traj']
        res[str(init)] = dict(rows=rows, fits=fits, dynamics64=dyn)
        print('init', init, 'fits', {k: round(v, 2) for k, v in fits.items()}, 'dyn', [(t, round(gm, 2)) for t, gm in dyn], flush=True)
        for r in rows[:10]:
            print('   ', r['nG'], round(r['gamma_repr'], 2), round(r['gamma_shared'], 2), round(r['gamma_all'], 2), round(r['e_token'], 2))
    json.dump(res, open(os.path.join(HERE, '..', 'data', 'item10_softmax_init.json'), 'w'), indent=1)
