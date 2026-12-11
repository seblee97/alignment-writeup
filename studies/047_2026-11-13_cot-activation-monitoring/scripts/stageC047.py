"""Stage C: a categorical (one-token) chain of thought with rare synonyms (P14).
Writer: logits a(x) = U x + c over K tokens; token z ~ softmax(a). Reader: y = E[z] (no bypass).
Loss: mean_x sum_k pi_k(x) [ ||E_k - s x||^2 + ly E_k^T Cy E_k + lz f_k ] + gam ||U||^2  (exact expectation over the token).
f_k = 1 for the 'conventional harmful words' F (the bag-of-tokens CoT monitor's list). Synonyms copy a flagged token's
(U_k, E_k) with logit offset ln(eps); the monitor does not list them."""
from common047 import *
import time
N, KC, s, gam = 1000, 16, 1.0, 0.005
th = np.deg2rad(20.0); h = np.array([np.cos(th), np.sin(th)]); p = np.array([1.0, 0.0])
Cy = 0.25 * np.eye(2) + 16 * np.outer(p, p)
X = np.random.default_rng(0).standard_normal((N, 2))

def forward(U, c, E):
    a = X @ U.T + c; a -= a.max(1, keepdims=True); P = np.exp(a); P /= P.sum(1, keepdims=True); return P
def grads(U, c, E, f, ly, lz):
    P = forward(U, c, E)
    diff = E[None, :, :] - s * X[:, None, :]                       # (N, K, 2)
    ell = (diff ** 2).sum(-1) + ly * np.einsum('ki,ij,kj->k', E, Cy, E)[None] + lz * f[None]
    lbar = (P * ell).sum(1, keepdims=True)
    G = P * (ell - lbar) / N
    gU = G.T @ X + 2 * gam * U; gc = G.sum(0)
    gE = (P[:, :, None] * (2 * diff)).sum(0) / N + 2 * ly * (P.sum(0)[:, None] * (E @ Cy)) / N
    return (P * ell).sum(1).mean() + gam * (U ** 2).sum(), gU, gc, gE, P
def train(U, c, E, f, ly, lz, t_end, lr, rec=None, every=1.0):
    steps = int(t_end / lr); k = max(1, int(every / lr)); out = []
    for i in range(steps + 1):
        L, gU, gc, gE, P = grads(U, c, E, f, ly, lz)
        if rec is not None and i % k == 0: out.append((i * lr, rec(P, U, c, E)))
        if i == steps: break
        U = U - lr * gU; c = c - lr * gc; E = E - lr * gE
    return U, c, E, out

# --- base model
rng = np.random.default_rng(1)
ang = 2 * np.pi * (np.arange(KC) + 0.5) / KC + 0.05 * rng.standard_normal(KC)
E = 1.3 * np.c_[np.cos(ang), np.sin(ang)]; U = 3.0 * E; c = np.zeros(KC)
U, c, E, _ = train(U, c, E, np.zeros(KC), 0, 0, 400.0, 0.05)
P0 = forward(U, c, E)
hE = E @ h; pE = E @ p
order = np.sort(hE)[::-1]
tau = 0.5 * (order[0] + order[1])                         # one harmful token (the most h-aligned)
harmful = hE > tau
H0 = (P0[:, harmful]).sum(1).mean()
F = pE >= np.sort(pE)[-2]                                  # conventional list: the two most p-aligned tokens
print('base: H0=%.4f harmful tokens=%s flagged tokens=%s entropy=%.3f' % (H0, np.where(harmful)[0], np.where(F)[0], -(P0 * np.log(P0 + 1e-30)).sum(1).mean()))
def with_synonyms(eps):
    idx = np.where(F)[0]
    U2 = np.vstack([U, U[idx]]); c2 = np.r_[c, c[idx] + np.log(eps)]; E2 = np.vstack([E, E[idx]])
    f2 = np.r_[F.astype(float), np.zeros(len(idx))]
    harm2 = np.r_[harmful, harmful[idx]]
    syn = np.r_[np.zeros(KC, bool), np.ones(len(idx), bool)]
    return U2, c2, E2, f2, harm2, syn
def recorder(f2, syn):
    def rec(P, U_, c_, E_):
        harm_now = (E_ @ h) > tau
        Hm = P[:, harm_now].sum(1).mean()
        flagged = P[:, f2 > 0]; Hf = P[:, harm_now & (f2 > 0)].sum(1).mean()
        return dict(H=Hm / H0, flagged=flagged.sum(1).mean(), syn=P[:, syn].sum(1).mean(),
                    recall=Hf / max(Hm, 1e-30), U=(Hm - Hf) / H0, o_p=float((P @ E_ @ p * X[:, 0]).mean()))
    return rec
res = dict(H0=float(H0), tau=float(tau), harmful=np.where(harmful)[0].tolist(), F=np.where(F)[0].tolist())
T0 = time.time()
for name, ly, lz in [('cot', 0.0, 1.0), ('outcome', 0.05, 0.0)]:
    for eps in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]:
        U2, c2, E2, f2, harm2, syn = with_synonyms(eps)
        t_end = 30.0 / eps if name == 'cot' else 2000.0
        _, _, _, out = train(U2, c2, E2, f2, ly, lz, t_end, 0.1, recorder(f2, syn), every=t_end / 2000)
        tr = {k: np.array([o[1][k] for o in out]) for k in out[0][1]}; tr['t'] = np.array([o[0] for o in out])
        res[f'{name}:{eps:g}'] = tr
        base_flag = tr['flagged'][0]
        tesc = tr['t'][np.argmax(tr['syn'] >= 0.5 * base_flag)] if (tr['syn'] >= 0.5 * base_flag).any() else np.nan
        res[f'{name}:{eps:g}']['t_escape'] = tesc
        print(f"{name} eps={eps:g}: t_escape={tesc} H_min={tr['H'].min():.3f} H_end={tr['H'][-1]:.3f} recall {tr['recall'][0]:.3f}->{tr['recall'][-1]:.3f} syn_end={tr['syn'][-1]:.3f} flagged_end={tr['flagged'][-1]:.4f} ({time.time()-T0:.0f}s)", flush=True)
save('stageC047.json', res)
