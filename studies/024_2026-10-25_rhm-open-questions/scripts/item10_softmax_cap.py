"""Study 024, item 10a (cap): per-synonym gamma at large counts in 021's bilinear softmax. Is the cap near 0.86 the
rarer synonyms' smaller meaning component (frequency-dependent embedding norm)?"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.synonym import zipf
import item10_softmax_init as S

def per_syn(NH, seed, wd):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); f = zipf(4, 1.0); m = len(f); K, D, d = 8, 64, 32; V = K * m
    Q, _ = np.linalg.qr(rng.standard_normal((D, K))); mu = Q.T * 2.0
    xs, ws = [], []
    for c in range(K):
        cnt = rng.multinomial(NH if c == 0 else 400, f)
        for j, nj in enumerate(cnt):
            if nj: xs.append(mu[c] + rng.standard_normal((nj, D))); ws.append(np.full(nj, c * m + j))
    X = torch.tensor(np.concatenate(xs), dtype=torch.float32); W = torch.tensor(np.concatenate(ws))
    A = torch.nn.Parameter(0.1 * torch.randn(d, D)); E = torch.nn.Parameter(0.1 * torch.randn(V, d)); cb = torch.nn.Parameter(torch.zeros(V))
    opt = torch.optim.Adam([A, E, cb], lr=0.03, weight_decay=wd)
    for t in range(800):
        opt.zero_grad(); torch.nn.functional.cross_entropy((X @ A.T) @ E.T + cb, W).backward(); opt.step()
    Ec = (E - E.mean(0)).detach().numpy()[:m]; G = Ec[0]
    xH = torch.tensor(mu[0], dtype=torch.float32); a = (A @ xH).detach().numpy(); a /= np.linalg.norm(a)
    return dict(NH=NH, seed=seed, wd=wd, counts=[int((W == j).sum()) for j in range(m)],
                ratio=[float(Ec[j] @ G / (G @ G)) for j in range(m)],          # gamma per synonym
                along=[float(Ec[j] @ a) for j in range(m)],                     # meaning component (along A mu_H)
                norm=[float(np.linalg.norm(Ec[j])) for j in range(m)])

rows = [per_syn(n, s, wd) for n in (1024, 4096) for s in (0, 1) for wd in (1e-4, 0.0)]
for r in rows:
    print(r['NH'], r['seed'], r['wd'], r['counts'], np.round(r['ratio'], 2), np.round(r['along'], 2), np.round(r['norm'], 2), flush=True)
json.dump(rows, open(os.path.join(HERE, '..', 'data', 'item10_softmax_cap.json'), 'w'), indent=1)
