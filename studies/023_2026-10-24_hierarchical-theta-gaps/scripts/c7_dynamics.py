"""Study 023, gap 8 (mechanism): once the softmax predicts the meaning, the expected gradient on a synonym's output
embedding has no meaning component left, only the directions that distinguish it from its synonyms (which are noise,
since the synonym is unpredictable). Prediction: the shared (meaning) part of the synonyms' embeddings stops growing
early, while each synonym's idiosyncratic part keeps growing. Tracks both during training."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
from actmon.synonym import zipf
torch.set_num_threads(2)
out = {}
for NH in (64, 512):
    D, d, K, S, steps = 64, 32, 8, 4.0, 3000
    f = zipf(4, 1.0); m = 4; V = K * m
    torch.manual_seed(0); rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((D, K))); mu = Q.T * np.sqrt(S)
    xs, ws = [], []
    for c in range(K):
        cnt = rng.multinomial(NH if c == 0 else 400, f)
        for j, nj in enumerate(cnt):
            if nj: xs.append(mu[c] + rng.standard_normal((nj, D))); ws.append(np.full(nj, c * m + j))
    X = torch.tensor(np.concatenate(xs), dtype=torch.float32); W = torch.tensor(np.concatenate(ws))
    A = torch.nn.Parameter(0.1 * torch.randn(d, D)); E = torch.nn.Parameter(0.1 * torch.randn(V, d)); cb = torch.nn.Parameter(torch.zeros(V))
    opt = torch.optim.Adam([A, E, cb], lr=0.03, weight_decay=1e-4)
    rows = []
    for t in range(1, steps + 1):
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy((X @ A.T) @ E.T + cb, W); loss.backward(); opt.step()
        if t in (10, 25, 50, 100, 200, 400, 800, 1600, 3000):
            with torch.no_grad():
                Ec = (E - E.mean(0)).numpy()[:m]
                fw = f / f.sum(); mean = fw @ Ec            # shared (meaning) part, frequency-weighted
                idio = Ec - mean
                G = Ec[0]; gam = float(np.mean(Ec[1:] @ G) / (G @ G))
                rows.append(dict(step=t, loss=float(loss), meaning=float(mean @ mean), idio_G=float(idio[0] @ idio[0]),
                                 idio_rare=float(np.mean(np.sum(idio[1:] ** 2, 1))), gamma=gam))
    out[NH] = rows
    print('N_H =', NH)
    for r in rows:
        print('  step %5d loss %.3f |meaning|^2 %.3f |idio_G|^2 %.3f |idio_rare|^2 %.3f gamma %.2f' % tuple(r.values()))
json.dump(out, open(os.path.join(HERE, '..', 'data', 'c7_dynamics.json'), 'w'), indent=1)
