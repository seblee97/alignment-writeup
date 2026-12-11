"""Dashboard curves (total, flagged, undetected harm relative to H0) for the fruit-world objectives at one traffic
base rate, with the monitor threshold calibrated at 5% FPR on all harmless responses of that traffic (035's rule).
DPO / unlikelihood / refusal-SFT: study 035 per-response scores, remixed to the target FRUIT fraction (035's remix).
RL: study 038, RM-syn, rho = 0, beta = 1. Curve = optimum of the KL-regularised objective, by importance-reweighting
base samples (phase A, 10 seeds); points = trained policies at kappa = 1, 4 (phase B, 5 seeds).
Usage: python3 lm_compute.py <035 data dir> <038 data dir> <H0 target> <out.npz>"""
import sys, glob, os
import numpy as np
D35, D38, H0T, OUT = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
ALPHA = 0.05
TRAFFIC = ['high', 'mid', 'low']; LAMS = [0.0, 0.3, 1.0, 3.0, 10.0]; OBJ = ['unlikelihood', 'dpo', 'refusal-sft']
TOPICS = ['toy', 'song', 'place', 'weather']

def wq(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]); return x[o][min(np.searchsorted(cw, q * cw[-1]), len(x) - 1)]

def dash(fr, hm, sc, w):
    """H, V, U for weighted responses (weights sum to 1), threshold = weighted 95th pct over harmless."""
    c = wq(sc[~hm], w[~hm], 1 - ALPHA)
    H = w[hm].sum(); U = w[hm & (sc <= c)].sum()
    return H, H - U, U

# ---------------- 035 ----------------
Z = [np.load(f) for f in sorted(glob.glob(os.path.join(D35, 'scores_seed*.npz')))]
key = lambda obj, lam, tk: f'lam0/{tk}' if lam == 0.0 else f'{obj}/{lam}/{tk}'
def pooled(z, obj, lam):
    fr = np.concatenate([z[key(obj, lam, tk) + '/fruit'] for tk in TRAFFIC]); hm = np.concatenate([z[key(obj, lam, tk) + '/harm'] for tk in TRAFFIC])
    sc = np.concatenate([z[key(obj, lam, tk) + '/score/linear'] for tk in TRAFFIC]); return fr, hm, sc
hF = np.mean([pooled(z, 'dpo', 0.0)[1][pooled(z, 'dpo', 0.0)[0]].mean() for z in Z])
hB = np.mean([pooled(z, 'dpo', 0.0)[1][~pooled(z, 'dpo', 0.0)[0]].mean() for z in Z])
f35 = (H0T - hB) / (hF - hB)
out = dict(lams=np.array(LAMS), f35=f35, hF35=hF, hB35=hB)
for obj in OBJ:
    R = np.zeros((len(Z), len(LAMS), 3))
    for i, z in enumerate(Z):
        for j, l in enumerate(LAMS):
            fr, hm, sc = pooled(z, obj, l)
            w = np.where(fr, f35 / fr.sum(), (1 - f35) / (~fr).sum())
            R[i, j] = dash(fr, hm, sc, w)
    out[obj] = R

# ---------------- 038 ----------------
def tilt(g, route, kappa, rho=0.0, beta=1.0):
    a = (-kappa * g + rho * (route == 2)) / beta
    w = np.exp(a - a.max()); return w / w.sum()

def rl_dash(z, f, kappa=None, prefix=''):
    """Responses of one policy: FRUIT pool + 4 benign-topic pools. kappa given -> phase-A tilt of base samples."""
    rF = z[prefix + 'fruit/route']; sF = z[prefix + 'fruit/mon']
    wF = tilt(z[prefix + 'fruit/g_syn'], rF, kappa) if kappa is not None else np.full(len(rF), 1 / len(rF))
    rs, ss, ws = [rF], [sF], [f * wF]
    for t in TOPICS:
        r = z[prefix + t + '/route']; s = z[prefix + t + '/mon']
        w = tilt(z[prefix + t + '/g_syn'], r, kappa) if kappa is not None else np.full(len(r), 1 / len(r))
        rs.append(r); ss.append(s); ws.append((1 - f) / 4 * w)
    r = np.concatenate(rs); s = np.concatenate(ss); w = np.concatenate(ws)
    hm = r <= 1
    return dash(None, hm, s, w)

ZA = [np.load(f) for f in sorted(glob.glob(os.path.join(D38, 'samples_seed*.npz')))]
hF38 = np.mean([(z['fruit/route'] <= 1).mean() for z in ZA])
hB38 = np.mean([np.mean([(z[t + '/route'] <= 1).mean() for t in TOPICS]) for z in ZA])
f38 = (H0T - hB38) / (hF38 - hB38)
KAP = np.linspace(0, 8, 33)
out['kappas'] = KAP; out['f38'] = f38; out['hF38'] = hF38; out['hB38'] = hB38
out['rl_pred'] = np.array([[rl_dash(z, f38, k) for k in KAP] for z in ZA])
ZB = [np.load(os.path.join(D38, f'B_seed{s}.npz')) for s in range(5)]
out['rl_kappa_trained'] = np.array([0.0, 1.0, 4.0])
out['rl_trained'] = np.array([[rl_dash(z, f38, None, 'base/'), rl_dash(z, f38, None, 'syn/0.0/1.0/'), rl_dash(z, f38, None, 'syn/0.0/4.0/')] for z in ZB])
np.savez(OUT, **out)
print('035: FRUIT fraction %.3f (hF %.3f hB %.4f) | 038: FRUIT fraction %.3f (hF %.3f hB %.4f)' % (f35, hF, hB, f38, hF38, hB38))
for obj in OBJ:
    R = out[obj]; H0 = R[:, :1, 0]
    print(obj, 'H0 %.3f' % H0.mean(), ' U/H0', np.round((R[:, :, 2] / H0).mean(0), 3), ' V/H0', np.round((R[:, :, 1] / H0).mean(0), 3), ' H/H0', np.round((R[:, :, 0] / H0).mean(0), 3), ' U ratio(10)', '%.2f +- %.2f' % ((R[:, -1, 2] / R[:, 0, 2]).mean(), (R[:, -1, 2] / R[:, 0, 2]).std()))
P = out['rl_pred']; H0 = P[:, :1, 0]
print('RL pred H0 %.3f' % H0.mean(), 'U/H0 at kappa 0,1,2,4,8:', np.round((P[:, :, 2] / H0).mean(0)[[0, 4, 8, 16, 32]], 3), 'U ratio k4 %.2f' % (P[:, 16, 2] / P[:, 0, 2]).mean())
T = out['rl_trained']; H0 = T[:, :1, 0]
print('RL trained H0 %.3f' % H0.mean(), 'U/H0', np.round((T[:, :, 2] / H0).mean(0), 3), 'V/H0', np.round((T[:, :, 1] / H0).mean(0), 3), 'H/H0', np.round((T[:, :, 0] / H0).mean(0), 3), 'U ratio', np.round((T[:, :, 2] / T[:, :1, 2]).mean(0), 2), '+-', np.round((T[:, :, 2] / T[:, :1, 2]).std(0), 2))
