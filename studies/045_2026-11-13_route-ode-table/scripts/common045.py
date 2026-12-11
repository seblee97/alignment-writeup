"""Study 045: shared setup. Reuses study 041's fruit-world machinery (scripts/common041.py) unchanged."""
import os, sys, json, time, hashlib
HERE045 = os.path.dirname(os.path.abspath(__file__))
STUDY045 = os.path.abspath(os.path.join(HERE045, '..')); ROOT045 = os.path.abspath(os.path.join(STUDY045, '..', '..'))
S041 = os.path.join(ROOT045, 'studies', '041_2026-11-11_kernel-dynamics-predict-verify')
sys.path.insert(0, os.path.join(S041, 'scripts')); sys.path.insert(0, os.path.join(ROOT045, 'src'))
os.environ.setdefault('WORK041', '/home/claude/work041')
from common041 import *                      # noqa: F401,F403  (tl, kn, prepare, train, route4, ...)
from actmon import route_ode as ro
DATA045 = os.path.join(STUDY045, 'data'); FIG = os.path.join(STUDY045, 'figures')   # (common041 defines STUDY/DATA for 041)
RUNS041 = os.path.join(S041, 'data', 'runs'); PRED041 = os.path.join(S041, 'data', 'pred')
for d in (DATA045, FIG, os.path.join(DATA045, 'runs'), os.path.join(DATA045, 'pred')): os.makedirs(d, exist_ok=True)
N_FEAT = 8000                                 # fresh base samples for the route features
SEEDS = {'harm': [0, 1, 2, 3, 4], 'benign': [0, 1, 2, 3, 4]}


@torch.no_grad()
def _noop(): pass


def mean_grad(model, X, chunk=1024):
    """Gradient of the mean response log-probability over the rows of X (one flat vector)."""
    model.zero_grad(); n = len(X)
    for i in range(0, n, chunk):
        (kn.resp_logprob(model, X[i:i + chunk]).sum() / n).backward()
    g = torch.cat([p.grad.reshape(-1) for p in model.parameters()]).double().clone(); model.zero_grad(); return g


def route_gram(base, S, seed, mix):
    """6x6 Gram of the route model (E, D, R, B route means; W, C set means), unbiased:
    route-route entries (diagonal included) from independent halves; route-set from the full route mean;
    set-set exact (the training sets are fixed). Route features are centred on the base average
    (the score identity sum_k pi0_k g_k = 0, imposed to remove its sampling noise)."""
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
    counts = [int((rt == k).sum()) for k in range(4)]
    return G, pi0, counts


def measured(run, pi0_eval=None, ess_min=100):
    """Measured log mass ratios along a run: importance-weighted on the 4000-sample base pool while its effective
    sample size is >= ess_min, otherwise from the fresh samples (041's rule)."""
    pi0 = run.get('pi0_eval', pi0_eval); out = []
    for c in run['checkpoints']:
        rec = dict(step=c['step'])
        for k, nm in enumerate('EDRB'):
            m = c[nm]
            floor = float(np.log(0.5 / 500 / pi0[k]))      # resolution of 500 fresh samples; IS values below it are clipped
            if m.get('is_logm') is not None and m.get('ess', 0) >= ess_min: rec[nm] = max(m['is_logm'], floor)
            else: rec[nm] = float(np.log(max(m['fresh'], 0.5 / 500) / pi0[k]))
            rec[nm + '_fresh'] = float(np.log(max(m['fresh'], 0.5 / 500) / pi0[k]))
        out.append(rec)
    return out
