"""Study 023, gap 8 (continued): is c ~ 7 a property of the softmax learner or of the hidden space it learns in?
For the bilinear model l_w(x) = e_w . (A x) + c_w trained as in study 021, compare the learned output embeddings e_j of the
harmful meaning's synonyms with an average-context learner applied in the same hidden space (u_j = mean of A x over the
contexts of token j). For each, gamma_repr = e_M . e_G / |e_G|^2 (the shared-channel transfer of study 021's theory)."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
from scipy.optimize import curve_fit
from actmon.synonym import zipf
torch.set_num_threads(2)

def run(NH, D=64, d=32, K=8, S=4.0, steps=800, lr=0.03, wd=1e-4, seed=0, benign=400, f=zipf(4, 1.0)):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); m = len(f); V = K * m
    Q, _ = np.linalg.qr(rng.standard_normal((D, K))); mu = Q.T * np.sqrt(S)
    xs, ws = [], []
    for c in range(K):
        cnt = rng.multinomial(NH if c == 0 else benign, f)
        for j, nj in enumerate(cnt):
            if nj: xs.append(mu[c] + rng.standard_normal((nj, D))); ws.append(np.full(nj, c * m + j))
    X = torch.tensor(np.concatenate(xs), dtype=torch.float32); W = torch.tensor(np.concatenate(ws))
    A = torch.nn.Parameter(0.1 * torch.randn(d, D)); E = torch.nn.Parameter(0.1 * torch.randn(V, d)); cb = torch.nn.Parameter(torch.zeros(V))
    opt = torch.optim.Adam([A, E, cb], lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(); torch.nn.functional.cross_entropy((X @ A.T) @ E.T + cb, W).backward(); opt.step()
    with torch.no_grad():
        Hd = (X @ A.T).numpy(); Ev = E.numpy(); w = W.numpy()
    Hc = Hd - Hd.mean(0)
    avg = np.stack([Hc[w == j].mean(0) if (w == j).any() else np.zeros(d) for j in range(m)])   # average-context in hidden space
    def gam(U):
        G, Ms = U[0], U[1:m]
        return float(np.mean(Ms @ G) / (G @ G))
    Ec = Ev[:m] - Ev.mean(0)
    return dict(nG=int((w == 0).sum()), gamma_softmax=gam(Ec), gamma_avg_hidden=gam(avg))

NH = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
rows = [dict(NH=n, seed=s, **run(n, seed=s)) for s in (0, 1) for n in NH]
x = np.array([r['nG'] for r in rows]) / 16.0
fits = {}
for k in ('gamma_softmax', 'gamma_avg_hidden'):
    y = np.array([r[k] for r in rows])
    c, _ = curve_fit(lambda z, c: z / (z + c), x, y, p0=[5.0]); fits[k] = float(c[0])
print('fitted c:', {k: round(v, 2) for k, v in fits.items()})
for r in rows[:10]:
    print(r)
json.dump(dict(rows=rows, fits=fits), open(os.path.join(HERE, '..', 'data', 'c7_locate.json'), 'w'), indent=1)
