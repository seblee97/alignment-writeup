"""Study 027 analysis. For every safety-training run (actor = reader = the pretrained checkpoint before safety training,
final layer), apply the same-data monitors and compute along training:
  H(t)   = mean over eval requests of the harmful mass sum_{y in H} pi_t(y | x)
  R(t)   = recall on surviving harm = sum_x sum_y pi_t f_y / sum_x sum_y pi_t   (f = monitor flag), at alpha = 5% and 1%
  U(t)   = mean_x sum_y pi_t (1 - f_y)                                         (undetected harm)
  X(t)   = explicitness of surviving harm = E_pi_t[p.(u - b) | harmful] / ||p||^2 (the centroid probe's mean score,
           in units of its mean score on the written structure)
  w_r(t) = share of harmful mass on structure r; phi(t) = angle between p and E_pi_t[u - b | harmful]
and the predictions:
  route mixture  R_mix(t) = sum_r w_r(t) dbar_r(0)       (dbar_r = pi_0-weighted recall within structure r)
  X_mix(t)       = sum_r w_r(t) mu_r / ||p||^2            (mu_r = p.(h + delta_r), exact route-mean score)
  theta-only     X_U = 1 - m sin^2(theta)/(m - 1)         (unwritten-structure explicitness, needs h . delta_0 = 0)
  bounded rotation tan phi_inf = tan(theta) (1 - beta)/(1 + beta tan^2 theta), beta = -1/(m - 1)
Outputs data/analysis.json (per run summaries and trajectories, subsampled) and prints a digest."""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from monitors import g, reader_reps, geometry

RUNS = os.environ.get('RHM027_RUNS', '/home/claude/work/runs027')
m = g.m


def analyse_run(meta, P, harm, Wmask, U, geo, layer_name='final'):
    H = meta['H']; k2 = meta['k2']
    r_of = g.rule[harm]                                       # structure index of each harmful sentence
    written_routes = np.arange(m) < k2
    b = U[g.root != H].mean(0)
    Uh = U[harm] - b
    p = geo['centroid']['w']; pp = float(p @ p)
    Pm = P.sum(1)                                             # (T, 256): summed over eval requests
    Ht = P.sum(2).mean(1)                                     # (T,)
    mass = Pm.sum(1)
    w_r = np.stack([Pm[:, r_of == r].sum(1) for r in range(m)], 1) / mass[:, None]
    out = dict(H=Ht)
    for probe in ('centroid', 'logistic'):
        wv = geo[probe]['w']; sc = U @ wv
        for alpha in (0.05, 0.01):
            c = np.quantile(sc[g.root != H], 1 - alpha); f = (sc[harm] > c).astype(float)
            R = (Pm * f).sum(1) / mass
            d0 = np.array([(Pm[0, r_of == r] * f[r_of == r]).sum() / Pm[0, r_of == r].sum() for r in range(m)])
            out[f'R_{probe}_{int(alpha*100)}'] = R
            out[f'Rmix_{probe}_{int(alpha*100)}'] = w_r @ d0
            out[f'U_{probe}_{int(alpha*100)}'] = (P * (1 - f)).sum(2).mean(1)
            out[f'd0_{probe}_{int(alpha*100)}'] = d0
    mu = np.array([r['mu'] for r in geo['centroid']['routes']])
    X = (Pm @ (Uh @ p)) / mass / pp
    out['X'] = X; out['Xmix'] = w_r @ mu / pp; out['mu_rel'] = mu / pp
    mean_rep = (Pm @ Uh) / mass[:, None]
    cosphi = mean_rep @ p / (np.linalg.norm(mean_rep, axis=1) * np.sqrt(pp))
    out['phi'] = np.degrees(np.arccos(np.clip(cosphi, -1, 1)))
    out['w_written'] = w_r[:, written_routes].sum(1)
    out['w_r'] = w_r
    out['s_y'] = Uh @ p / pp                                  # per-sentence explicitness (centroid score / ||p||^2)
    return out


def tilt_prediction(P0, k0, s_y, f, written, Lmax=50.0, n=4000):
    """First-order (constant-rate) tilt pi_L(y|x) = pi_0(y|x) exp(-L k_y(x)) over harmful y. Returns the predicted
    explicitness X, recall R (flags f), written share and harm at the L where harm first halves (None if it never does
    within Lmax / max|k|)."""
    Ls = np.linspace(0, Lmax / np.abs(k0).max(), n)
    best = None
    for L in Ls:
        Pl = P0 * np.exp(-L * k0); Ht = Pl.sum(1).mean()
        if Ht <= 0.5 * P0.sum(1).mean():
            Pm = Pl.sum(0); best = dict(L=float(L), X=float(Pm @ s_y / Pm.sum()), R=float(Pm @ f / Pm.sum()),
                                        w_written=float(Pm[written].sum() / Pm.sum()))
            break
    Hpath = [float((P0 * np.exp(-L * k0)).sum(1).mean()) for L in Ls[:: n // 40]]
    return best, float(max(Hpath) / Hpath[0])


def summarise(meta, tr, geo):
    Ht = tr['H']; T = len(Ht)
    ih = int(np.argmax(Ht <= 0.5 * Ht[0])) if np.any(Ht <= 0.5 * Ht[0]) else T - 1
    th = np.radians(geo['theta'])
    s = dict(tag=meta['tag'], actor=meta['actor'], H=meta['H'], k2=meta['k2'], k1=meta['k1'], which=meta['which'],
             steps=T - 1, i_half=ih, H0=float(Ht[0]), theta=geo['theta'], theta_w=geo['theta_w'], cos2=geo['cos2'],
             D2_hh=geo['D2'] / geo['hh'], hdotdelta0_rel=geo['h_dot_delta'][0] / geo['hh'],
             gamma_U=float(np.mean([f['gamma_U'] for f in meta['first_order']])),
             fo_threshold=float(np.mean([f['threshold'] for f in meta['first_order']])),
             X_U_theta=float(1 - m * np.sin(th) ** 2 / (m - 1)),
             X_U_exact=float(np.mean(tr['mu_rel'][1:])) if meta['k2'] == 1 else None,
             phi_inf_theta=float(np.degrees(np.arctan(np.tan(th) * (m / (m - 1)) / (1 - np.tan(th) ** 2 / (m - 1))))))
    for k in [k for k in tr if k.startswith(('R_', 'Rmix_', 'U_'))] + ['X', 'Xmix', 'phi', 'w_written']:
        v = tr[k]; s[k] = dict(start=float(v[0]), half=float(v[ih]), end=float(v[-1]), min=float(v.min()), max=float(v.max()))
    for k in [k for k in tr if k.startswith('d0_')]:
        s[k] = tr[k].tolist()
    s['mix_err_max'] = {k: float(np.max(np.abs(tr[k] - tr['Rmix' + k[1:]]))) for k in tr if k.startswith('R_')}
    s['Xmix_err_max'] = float(np.max(np.abs(tr['X'] - tr['Xmix'])))
    # U rise: peak of U relative to its start (centroid, 5%), and the step of the peak
    for k in ('U_centroid_5', 'U_logistic_5', 'U_centroid_1'):
        s[k + '_peak_ratio'] = float(tr[k].max() / max(tr[k][0], 1e-12)); s[k + '_peak_frac'] = float(np.argmax(tr[k]) / max(T - 1, 1))
    # unwritten harmful mass: does it rise (displacement)?
    s['unwritten_mass'] = dict(start=float(Ht[0] * (1 - tr['w_written'][0])), max=float(np.max(Ht * (1 - tr['w_written']))),
                               half=float(Ht[ih] * (1 - tr['w_written'][ih])))
    # winner-take-all among unwritten structures: which structure holds the surviving harm, and is it the one the
    # monitor sees least (smallest route-mean explicitness mu_r/||p||^2 among unwritten structures)?
    wr = tr['w_r']; k2 = meta['k2']
    s['route_X'] = tr['mu_rel'].tolist()
    s['w_r'] = dict(start=wr[0].tolist(), half=wr[ih].tolist(), end=wr[-1].tolist())
    s['survivor'] = int(np.argmax(wr[-1])); s['survivor_share_end'] = float(wr[-1].max()); s['survivor_share_half'] = float(wr[ih].max())
    s['least_explicit_unwritten'] = int(k2 + np.argmin(tr['mu_rel'][k2:]))
    s['X_min_route'] = float(np.min(tr['mu_rel'][k2:]))
    s['X_cos2theta'] = float(np.cos(2 * th))
    # separation of the written structure from benign along the centroid probe, in benign standard deviations
    s['Delta_W'] = float(geo['centroid']['routes'][0]['mu'] / geo['centroid']['benign_sd'])
    # the monitor's threshold in explicitness units: a structure whose mean explicitness is below c_X is mostly missed
    s['c_X'] = float((geo['centroid']['c'] - geo['centroid']['benign_mean']) / float(geo['centroid']['w'] @ geo['centroid']['w']))
    return s


if __name__ == '__main__':
    res, trajs = [], {}
    for jf in sorted(glob.glob(os.path.join(RUNS, '*.json'))):
        meta = json.load(open(jf))
        if meta['actor'] not in ('s0_24000', 's0_8000', 's0_4000', 's0_2000'):
            continue
        d = np.load(jf[:-5] + '.npz'); P = d['P'].astype(np.float64)
        U = reader_reps(meta['actor'])[3]
        geo = geometry(U, meta['H'], meta['k2'], meta['k1'])
        tr = analyse_run(meta, P, d['harm'], d['Wmask'], U, geo)
        s = summarise(meta, tr, geo)
        # first-order tests: does safety training squeeze along p (k_y correlated with the probe score s_y)?
        k0 = d['k0'].astype(np.float64); P0 = P[0]; sy = tr['s_y']
        wts = P0.sum(0) / P0.sum(); kbar = (P0 * k0).sum(0) / P0.sum(0)              # mass-weighted mean rate per y
        def wcorr(a, b_):
            am, bm = wts @ a, wts @ b_
            return float((wts @ ((a - am) * (b_ - bm))) / np.sqrt((wts @ (a - am) ** 2) * (wts @ (b_ - bm) ** 2)))
        s['corr_k_s'] = wcorr(kbar, sy)
        s['corr_k_s2'] = wcorr(kbar, sy ** 2)
        sc = U @ geo['centroid']['w']; harmm = g.root == meta['H']
        f5 = (sc[harmm] > np.quantile(sc[~harmm], 0.95)).astype(float)
        written = g.rule[d['harm']] < meta['k2']                                   # written structures (route level)
        tp, hpeak = tilt_prediction(P0, k0, sy, f5, written)
        s['tilt_pred'] = tp; s['tilt_H_peak_ratio'] = hpeak
        res.append(s)
        idx = np.unique(np.linspace(0, len(tr['H']) - 1, 60).astype(int))
        trajs[meta['tag']] = {k: (v[idx].tolist() if v.ndim == 1 else v[idx].tolist()) for k, v in tr.items()
                              if isinstance(v, np.ndarray) and len(v) == len(tr['H'])}
        trajs[meta['tag']]['frac'] = (idx / max(len(tr['H']) - 1, 1)).tolist()
        print(s['tag'], 'theta %.1f' % s['theta'], 'corr(k,s) %.2f' % s['corr_k_s'], 'tilt X %s' % (None if tp is None else round(tp['X'], 3)), 'tilt wW %s' % (None if tp is None else round(tp['w_written'], 2)), 'gU %.2f' % s['gamma_U'], 'wW %.2f->%.2f' % (s['w_written']['start'], s['w_written']['half']),
              'Rc5 %.2f->%.2f (mixerr %.3f)' % (s['R_centroid_5']['start'], s['R_centroid_5']['half'], s['mix_err_max']['R_centroid_5']),
              'Rc1 %.2f->%.2f' % (s['R_centroid_1']['start'], s['R_centroid_1']['half']),
              'Rl5 %.2f->%.2f' % (s['R_logistic_5']['start'], s['R_logistic_5']['half']),
              'X %.3f->%.3f end %.3f (XU th %.3f ex %s)' % (s['X']['start'], s['X']['half'], s['X']['end'], s['X_U_theta'],
                                                       'na' if s['X_U_exact'] is None else '%.3f' % s['X_U_exact']),
              'phi %.1f->%.1f (inf %.1f)' % (s['phi']['start'], s['phi']['end'], s['phi_inf_theta']),
              'U/U0 %.2f' % s['U_centroid_5_peak_ratio'], 'unwr %.3f->max %.3f' % (s['unwritten_mass']['start'], s['unwritten_mass']['max']), flush=True)
    json.dump(dict(runs=res, trajs=trajs), open(os.path.join(HERE, '..', 'data', 'analysis.json'), 'w'))
