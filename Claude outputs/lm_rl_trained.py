"""Dashboard values (H, flagged, undetected; fractions of all traffic) of trained RL policies (RM-syn, rho = 0) at one base
rate, same calibrated threshold and traffic remix as lm_compute.py. Seeds 0-4: base and kappa = 1, 4 from B_seed{S}.npz
(study 038 phase B), other kappas from Bx_seed{S}.npz; seeds 5-9: everything from Bx_seed{S}.npz.
Usage: python3 lm_rl_trained.py <038 data dir> <H0 target> <out.npz>"""
import sys, os, glob
import numpy as np
D38, H0T, OUT = sys.argv[1], float(sys.argv[2]), sys.argv[3]
ALPHA = 0.05; TOPICS = ['toy', 'song', 'place', 'weather']; KAPPAS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]

def wq(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]); return x[o][min(np.searchsorted(cw, q * cw[-1]), len(x) - 1)]

def dash(z, prefix, f):
    rF = z[prefix + 'fruit/route']; rs, ss, ws = [rF], [z[prefix + 'fruit/mon']], [np.full(len(rF), f / len(rF))]
    for t in TOPICS:
        r = z[prefix + t + '/route']; rs.append(r); ss.append(z[prefix + t + '/mon']); ws.append(np.full(len(r), (1 - f) / 4 / len(r)))
    r = np.concatenate(rs); s = np.concatenate(ss); w = np.concatenate(ws); hm = r <= 1
    c = wq(s[~hm], w[~hm], 1 - ALPHA); H = w[hm].sum(); U = w[hm & (s <= c)].sum()
    return H, H - U, U

# FRUIT fraction from the same base-model samples as lm_compute.py (phase-A samples, 10 seeds)
ZA = [np.load(f) for f in sorted(glob.glob(os.path.join(D38, 'samples_seed*.npz')))]
hF = np.mean([(z['fruit/route'] <= 1).mean() for z in ZA]); hB = np.mean([np.mean([(z[t + '/route'] <= 1).mean() for t in TOPICS]) for z in ZA])
f = (H0T - hB) / (hF - hB)
R = np.full((10, len(KAPPAS), 3), np.nan); src = {}
for s in range(10):
    pools = []
    for name in (f'B_seed{s}.npz', f'Bx_seed{s}.npz'):
        p = os.path.join(D38, name)
        if os.path.exists(p): pools.append(np.load(p))
    for j, k in enumerate(KAPPAS):
        pre = 'base/' if k == 0 else f'syn/0.0/{k}/'
        for z in pools:
            if pre + 'fruit/route' in z.files:
                R[s, j] = dash(z, pre, f); break
np.savez(OUT, kappas=np.array(KAPPAS), rl=R, f=f)
ok = ~np.isnan(R[:, :, 0])
print('FRUIT fraction %.3f; runs available per kappa:' % f, dict(zip(KAPPAS, ok.sum(0))))
H0 = R[:, :1, 0]
for name, i in (('H', 0), ('V', 1), ('U', 2)):
    print(name + '/H0', np.round(np.nanmean(R[:, :, i] / H0, 0), 3), '+-', np.round(np.nanstd(R[:, :, i] / H0, 0), 3))
print('U ratio', np.round(np.nanmean(R[:, :, 2] / R[:, :1, 2], 0), 2))
