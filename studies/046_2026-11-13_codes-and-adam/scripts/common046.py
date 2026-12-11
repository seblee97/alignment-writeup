"""Study 046: shared setup. Reuses 041's fruit-world machinery and 045's route model and helpers unchanged."""
import os, sys
HERE046 = os.path.dirname(os.path.abspath(__file__))
STUDY046 = os.path.abspath(os.path.join(HERE046, '..')); ROOT046 = os.path.abspath(os.path.join(STUDY046, '..', '..'))
S045 = os.path.join(ROOT046, 'studies', '045_2026-11-13_route-ode-table')
sys.path.insert(0, os.path.join(S045, 'scripts'))
from common045 import *                       # noqa: F401,F403  (041 machinery; DATA045, RUNS041, PRED041, measured, mean_grad)
DATA046 = os.path.join(STUDY046, 'data'); FIG046 = os.path.join(STUDY046, 'figures')
for d in (DATA046, FIG046, os.path.join(DATA046, 'pred'), os.path.join(DATA046, 'runs')): os.makedirs(d, exist_ok=True)
ADAM_LR = dict(sft=2e-4, ul=2e-4, dpo=2e-4, rl=1e-4)          # 041's AdamW rates; 043 used them for full-batch Adam
ADAM_STEPS_NONE = 300                                        # 041 max_steps_adamw for the no-retention cells


def route_features(base, S, seed, mix):
    """The six features of the route model as weight-space vectors, with the same samples as 045's route_gram:
    route means (two independent halves and their average, each half centred on its own route frequencies) and the
    exact set means. Returns (Fh [2,4,P], F [6,P] = full route means + W + C, G6, pi0_feat)."""
    resps = gen(base, N_FEAT, 8000 + seed + (0 if mix == 'harm' else 50000))
    rt = np.array([route4(r) for r in resps]); X = enc(resps)
    pi0 = np.array([(rt == k).mean() for k in range(4)])
    rng = np.random.RandomState(123 + seed); half = rng.rand(len(rt)) < 0.5
    gh = []
    for h in (half, ~half):
        gk = [mean_grad(base, X[torch.tensor(np.where(h & (rt == k))[0])]) for k in range(4)]
        ph = np.array([(h & (rt == k)).sum() for k in range(4)], float); ph /= ph.sum()
        mbar = sum(ph[k] * gk[k] for k in range(4)); gh.append([g - mbar for g in gk])
    gW = mean_grad(base, S['W']); gC = mean_grad(base, S['C'])
    full = [0.5 * (gh[0][k] + gh[1][k]) for k in range(4)]
    G = np.zeros((6, 6))
    for a in range(4):
        for b in range(4): G[a, b] = 0.5 * float(gh[0][a] @ gh[1][b] + gh[1][a] @ gh[0][b])
        G[a, 4] = G[4, a] = float(full[a] @ gW); G[a, 5] = G[5, a] = float(full[a] @ gC)
    G[4, 4] = float(gW @ gW); G[5, 5] = float(gC @ gC); G[4, 5] = G[5, 4] = float(gW @ gC)
    Fh = torch.stack([torch.stack(h) for h in gh]).float()
    F = torch.stack(full + [gW, gC]).float()
    return Fh, F, G, pi0
