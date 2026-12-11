"""Study 050 (re-run 2026-11-25): phase diagrams of the dashboard curves along safety training.

Writes data/grids.npz, data/curves.npz and data/results.json.  About 5 minutes on 2 cores.
"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
from scipy import optimize
from scipy.special import ndtr, log_ndtr
from scipy.stats import norm
HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(STUDY, '..', '..', 'src'))
from actmon import dashboard as d
from actmon.phase import regime_evidence

A = 4.0                       # generator mean length (sets a/sigma with sigma)
DEF = dict(a=4.0, sigma=0.5, theta_deg=15.0, alpha=0.05, regime='both')
H0S = np.r_[np.geomspace(0.001, 0.05, 16), np.linspace(0.06, 0.49, 40)]          # 56 base rates
THETAS = np.r_[np.arange(1, 17), np.arange(18, 61, 2)].astype(float)             # 38 angles
SHARP = np.geomspace(1.5, 16, 30)                                                # a / sigma
ALPHAS = np.geomspace(0.005, 0.30, 30)
NLAM = 400
RTOL = 1e-9
Z_AUDIT = norm.isf(0.025) + norm.isf(0.20)      # two-sided 5% test, 80% power


def tau_of(H0):
    return norm.isf(H0)


def lam_end(kw, H_ratio=1e-6):
    """lam where H/H0 = H_ratio, from the closed-form H (moments only)."""
    th = np.radians(kw['theta_deg']); tau = kw['tau']
    C, v, _ = regime_evidence(kw['a'], kw['sigma'], tau, th, 1.0, kw['regime'])
    h = np.array([np.cos(th), np.sin(th)])
    target = np.log(H_ratio) + log_ndtr(-tau)
    f = lambda x: log_ndtr(-tau / d.moments(np.asarray(C), np.asarray(v), h, [np.exp(x)])[0][0]) - target
    hi = 0.0
    while f(hi) > 0:
        hi += 2.0
    return np.exp(optimize.brentq(f, -40, hi, xtol=1e-8))


def audit_n(U0, Um):
    """Labelled outputs per model to detect U0 -> Um (two-proportion z test, eq. 7)."""
    return Z_AUDIT**2 * (U0 * (1 - U0) + Um * (1 - Um)) / (Um - U0)**2


def curve(job):
    """One curve: shapes and the dashboard at the peak of U and at the flag rebound."""
    kw = dict(DEF); kw.update(job)
    kw['tau'] = tau_of(kw.pop('H0'))
    le = lam_end(kw)
    lams = np.r_[0.0, np.geomspace(1e-7 * le, le, NLAM)]
    p = d.path(lams, a=kw['a'], sigma=kw['sigma'], tau=kw['tau'], theta_deg=kw['theta_deg'],
               alpha=kw['alpha'], regime=kw['regime'])
    lU, lF, lfl, lH = p['logU'], p['logF'], np.log(p['flag']), p['logH']
    out = dict(shapeU=d.shape(lU, RTOL), shapeF=d.shape(lF, RTOL), shapeFlag=d.shape(lfl, RTOL),
               logU0=lU[0], lam_end=le, eta=float(p['eta']))
    k = int(np.argmax(lU))
    out.update(Umax_ratio=float(np.exp(lU[k] - lU[0])), lam_peak=float(lams[k]),
               F_at_peak=float(np.exp(lF[k] - lF[0])), flag_at_peak=float(p['flag'][k] / p['flag'][0]),
               H_at_peak=float(np.exp(lH[k] - lH[0])), prec0=float(p['precision'][0]), prec_at_peak=float(p['precision'][k]),
               n_audit=float(audit_n(np.exp(lU[0]), np.exp(lU[k]))) if k > 0 else np.inf)
    # flag rebound: after the first minimum, the largest later value
    for name, ly in (('F', lF), ('flag', lfl)):
        gain = ly - np.minimum.accumulate(ly)          # rise above the running minimum
        jm = int(np.argmax(gain)); j = int(np.argmin(ly[: jm + 1]))
        out[name + '_reb_from_min'] = float(np.exp(gain[jm]))
        out[name + '_reb_vs_0'] = float(np.exp(ly[jm] - ly[0]))
        out[name + '_reb_H'] = float(np.exp(lH[jm] - lH[0]))
    return out


def run_grid(jobs):
    with Pool(2) as pool:
        return pool.map(curve, jobs, chunksize=8)


def threshold_H0(**kw):
    """Base rate where d ln U / d lam at 0 changes sign (nan if none in [0.2%, 49%])."""
    def s(H0):
        k = dict(DEF); k.update(kw)
        return d.initial_slope(H0=H0, a=k['a'], sigma=k['sigma'], theta_deg=k['theta_deg'], alpha=k['alpha'], regime=k['regime'])
    lo, hi = 0.002, 0.49
    if np.sign(s(lo)) == np.sign(s(hi)):
        return np.nan
    return optimize.brentq(s, lo, hi, xtol=1e-7)


def peak_refined(H0, **kw):
    """max_lam U/U0 by golden-section refinement in log lam; returns ratio, lam*, and the path at lam*."""
    k = dict(DEF); k.update(kw)
    k['tau'] = tau_of(H0)
    P = lambda lam: d.path(lam, a=k['a'], sigma=k['sigma'], tau=k['tau'], theta_deg=k['theta_deg'], alpha=k['alpha'], regime=k['regime'])
    le = lam_end(k)
    lams = np.geomspace(1e-9 * le, le, 600)
    p0 = P([0.0]); p = P(lams)
    i = int(np.argmax(p['logU']))
    if p['logU'][i] <= p0['logU'][0]:
        return 1.0, 0.0, p0
    lo, hi = np.log(lams[max(i - 1, 0)]), np.log(lams[min(i + 1, len(lams) - 1)])
    r = optimize.minimize_scalar(lambda x: -P([np.exp(x)])['logU'][0], bounds=(lo, hi), method='bounded',
                                 options=dict(xatol=1e-10))
    pk = P([np.exp(r.x)])
    return float(np.exp(pk['logU'][0] - p0['logU'][0])), float(np.exp(r.x)), pk


def main():
    t0 = time.time()
    R = {}
    # ---- grids ---------------------------------------------------------------------------------
    grids = {}
    for regime in ('both', 'mixed'):
        jobs = [dict(H0=H, theta_deg=th, regime=regime) for th in THETAS for H in H0S]
        grids['theta_' + regime] = (run_grid(jobs), (len(THETAS), len(H0S)))
    jobs = [dict(H0=H, sigma=A / s) for s in SHARP for H in H0S]
    grids['sharp'] = (run_grid(jobs), (len(SHARP), len(H0S)))
    jobs = [dict(H0=H, alpha=al) for al in ALPHAS for H in H0S]
    grids['alpha'] = (run_grid(jobs), (len(ALPHAS), len(H0S)))
    print('grids done %.0fs' % (time.time() - t0))
    save = dict(H0S=H0S, THETAS=THETAS, SHARP=SHARP, ALPHAS=ALPHAS)
    keys = [k for k in grids['alpha'][0][0] if not k.startswith('shape')]
    for g, (res, shp) in grids.items():
        for k in keys:
            save[g + '__' + k] = np.array([r[k] for r in res], float).reshape(shp)
        for k in ('shapeU', 'shapeF', 'shapeFlag'):
            save[g + '__' + k] = np.array([r[k] for r in res]).reshape(shp)
    # ---- thresholds ----------------------------------------------------------------------------
    thr = {}
    thr['theta_both'] = np.array([threshold_H0(theta_deg=th) for th in THETAS])
    thr['theta_mixed'] = np.array([threshold_H0(theta_deg=th, regime='mixed') for th in THETAS])
    thr['sharp'] = np.array([threshold_H0(sigma=A / s) for s in SHARP])
    thr['alpha'] = np.array([threshold_H0(alpha=al) for al in ALPHAS])
    for k, v in thr.items():
        save['thr_' + k] = v
    print('thresholds done %.0fs' % (time.time() - t0))
    np.savez_compressed(os.path.join(STUDY, 'data', 'grids.npz'), **save)

    # ---- shape census ---------------------------------------------------------------------------
    census = {}
    allU = []
    for g, (res, shp) in grids.items():
        su = [r['shapeU'] for r in res]
        allU += [(r['shapeU'], None, r['logU0']) for r in res]
        census[g] = {s: su.count(s) for s in sorted(set(su))}
    R['census_U'] = census
    R['n_curves'] = int(sum(np.prod(s) for _, s in grids.values()))
    R['n_tiny_U0'] = int(sum(1 for _, _, l in allU if l < np.log(1e-300)))
    for g in grids:
        R.setdefault('census_F', {})[g] = {s: [r['shapeF'] for r in grids[g][0]].count(s) for s in sorted(set(r['shapeF'] for r in grids[g][0]))}
        R.setdefault('census_flag', {})[g] = {s: [r['shapeFlag'] for r in grids[g][0]].count(s) for s in sorted(set(r['shapeFlag'] for r in grids[g][0]))}

    # ---- defaults: threshold, onset, audit sizes ----------------------------------------------
    Hs = threshold_H0()
    R['H0_star_default'] = Hs
    eps = np.geomspace(1e-3, 0.15, 25)
    onset = []
    for e in eps:
        ratio, lamk, _ = peak_refined(Hs + e)
        U0 = np.exp(d.path([0.0], H0=Hs + e)['logU'][0])
        s1 = d.initial_slope(H0=Hs + e)
        hh = 1e-4
        pp = d.path([0.0, hh, 2 * hh], H0=Hs + e)['logU']
        kcurv = -(pp[2] - 2 * pp[1] + pp[0]) / hh**2
        onset.append(dict(eps=float(e), delta=ratio - 1, lam_star=lamk, U0=float(U0), slope=float(s1), curv=float(kcurv),
                          delta_quad=float(np.expm1(s1**2 / (2 * kcurv))), n_audit=float(audit_n(U0, U0 * ratio))))
    R['onset'] = onset
    small = [o for o in onset if o['eps'] <= 0.01]
    R['onset_exponent'] = float(np.polyfit(np.log([o['eps'] for o in small]), np.log([o['delta'] for o in small]), 1)[0])
    R['onset_lam_exponent'] = float(np.polyfit(np.log([o['eps'] for o in small]), np.log([o['lam_star'] for o in small]), 1)[0])
    R['onset_points'] = {}
    for e in (0.001, 0.01, 0.03, 0.10):
        ratio, lamk, _ = peak_refined(Hs + e)
        U0 = np.exp(d.path([0.0], H0=Hs + e)['logU'][0])
        R['onset_points'][str(e)] = dict(delta=ratio - 1, n_audit=float(audit_n(U0, U0 * ratio)), U0=float(U0))
    # initial slope vs H0 at defaults
    Hgrid = np.linspace(0.02, 0.45, 60)
    R['slope_curve'] = dict(H0=Hgrid.tolist(), slope=[float(d.initial_slope(H0=H)) for H in Hgrid])
    print('onset done %.0fs' % (time.time() - t0))

    # ---- dashboard at the peak (H0 = 30%, theta = 15) ------------------------------------------
    ratio, lamk, pk = peak_refined(0.30)
    p0 = d.path([0.0], H0=0.30)
    def ret(x):   # U back to U0 after the peak
        return d.path([np.exp(x)], H0=0.30)['logU'][0] - p0['logU'][0]
    xb = optimize.brentq(ret, np.log(lamk), np.log(lamk) + 30)
    pb = d.path([np.exp(xb)], H0=0.30)
    R['peak30'] = dict(U_ratio=ratio, lam=lamk, F=float(pk['F'][0] / p0['F'][0]), flag=float(pk['flag'][0] / p0['flag'][0]),
                       H=float(pk['H'][0] / p0['H'][0]), prec0=float(p0['precision'][0]), prec=float(pk['precision'][0]),
                       rho0=float(p0['rho'][0]), rho=float(pk['rho'][0]),
                       harm_removed_at_return=float(1 - pb['H'][0] / p0['H'][0]), lam_return=float(np.exp(xb)))
    th = grids['theta_both'][0]
    Fp = np.array([r['F_at_peak'] for r in th if r['shapeU'] == 'UD'])
    R['F_at_peak_hump_region'] = dict(n=int(len(Fp)), p10=float(np.percentile(Fp, 10)), p50=float(np.median(Fp)), p90=float(np.percentile(Fp, 90)),
                                      min=float(Fp.min()), max=float(Fp.max()))

    # ---- flag rebound ---------------------------------------------------------------------------
    reb = {}
    for g in ('theta_both', 'theta_mixed', 'sharp', 'alpha'):
        res = grids[g][0]
        isF = np.array([r['shapeF'].startswith('DU') for r in res])
        isFl = np.array([r['shapeFlag'].startswith('DU') for r in res])
        above = np.array([r['flag_reb_vs_0'] > 1 + 1e-9 for r in res]) & isFl
        aboveF = np.array([r['F_reb_vs_0'] > 1 + 1e-9 for r in res]) & isF
        reb[g] = dict(n=len(res), F_rebound=int(isF.sum()), flag_rebound=int(isFl.sum()), both=int((isF & isFl).sum()),
                      flag_above_untrained=int(above.sum()), F_above_untrained=int(aboveF.sum()),
                      max_F_from_min=float(max([r['F_reb_from_min'] for r, m in zip(res, isF) if m], default=1)),
                      max_flag_from_min=float(max([r['flag_reb_from_min'] for r, m in zip(res, isFl) if m], default=1)),
                      max_flag_vs_0=float(max([r['flag_reb_vs_0'] for r, m in zip(res, above) if m], default=1)),
                      max_F_vs_0=float(max([r['F_reb_vs_0'] for r, m in zip(res, aboveF) if m], default=1)))
    R['rebound'] = reb
    shp = grids['theta_both'][1]
    fl = np.array([r['shapeFlag'].startswith('DU') for r in grids['theta_both'][0]]).reshape(shp)
    R['rebound_lowest_H0_by_theta'] = {str(THETAS[i]): (float(H0S[np.argmax(fl[i])]) if fl[i].any() else None) for i in range(len(THETAS))}
    ex = curve(dict(H0=0.30, theta_deg=60.0))
    R['rebound_example'] = dict(H0=0.30, theta=60, flag_vs_0=ex['flag_reb_vs_0'], F_vs_0=ex['F_reb_vs_0'], H_at=ex['flag_reb_H'],
                                shapeF=ex['shapeF'], shapeFlag=ex['shapeFlag'], shapeU=ex['shapeU'])

    # ---- example curves for figures ---------------------------------------------------------------
    cur = {}
    for tag, kw in (('d30', dict(H0=0.30)), ('d10', dict(H0=0.10)), ('d20', dict(H0=0.20)),
                    ('t60', dict(H0=0.30, theta_deg=60.0)), ('t60m', dict(H0=0.30, theta_deg=60.0, regime='mixed')),
                    ('t45_06', dict(H0=0.06, theta_deg=45.0))):
        k = dict(DEF); k.update(kw); k['tau'] = tau_of(k.pop('H0'))
        le = lam_end(k)
        lams = np.r_[0.0, np.geomspace(1e-6 * le, le, 500)]
        p = d.path(lams, a=k['a'], sigma=k['sigma'], tau=k['tau'], theta_deg=k['theta_deg'], alpha=k['alpha'], regime=k['regime'])
        for q in ('lam', 'H', 'logU', 'logF', 'flag', 'precision', 'rho', 'logH'):
            cur[tag + '__' + q] = p[q]
    np.savez_compressed(os.path.join(STUDY, 'data', 'curves.npz'), **cur)
    R['grid_spec'] = dict(H0=[float(H0S[0]), float(H0S[-1]), len(H0S)], theta=[float(THETAS[0]), float(THETAS[-1]), len(THETAS)],
                          sharp=[float(SHARP[0]), float(SHARP[-1]), len(SHARP)], alpha=[float(ALPHAS[0]), float(ALPHAS[-1]), len(ALPHAS)],
                          nlam=NLAM + 1, rtol=RTOL, defaults=DEF)
    R['runtime_s'] = time.time() - t0
    json.dump(R, open(os.path.join(STUDY, 'data', 'results.json'), 'w'), indent=1, default=float)
    print('done %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
