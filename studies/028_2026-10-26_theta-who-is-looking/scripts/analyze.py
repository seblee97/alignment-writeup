"""Study 028 analysis: theta depends on who is looking.
A. theta_M of the written set in every reader (checkpoint x layer), topics 0-3, generators 1x4 and 1x1.
B. Actor x monitor grid: for each safety-training run of 027 (generator 1x4, whole network), apply same-data monitors
   built in other readers' representations (final layer; centroid and logistic; alpha 5% and 1%).
C. Self-monitoring with drift: the probe is trained on the actor's own activations before safety training and applied to
   its activations after (at harm-halving and at the end), with the threshold frozen or recalibrated.
Writes data/analysis.json."""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
S027 = os.path.join(HERE, '..', '..', '027_2026-10-26_bridge-theta-amplification', 'scripts')
sys.path.insert(0, S027)
import numpy as np
from monitors import g, reader_reps, geometry, MODELS

RUNS = os.environ.get('RHM027_RUNS', '/home/claude/work/runs027')
m = g.m
READERS = [os.path.basename(f)[:-3] for f in sorted(glob.glob(os.path.join(MODELS, '*.pt')))]
STEPS = lambda n: int(n.split('_')[1])
LAYERS = ('block1', 'block2', 'block3', 'final')


def part_a():
    out = []
    for name in READERS:
        reps = reader_reps(name)
        for lay in range(4):
            for H in range(4):
                for k2, k1 in ((1, 4), (1, 1)):
                    geo = geometry(reps[lay], H, k2, k1, logistic=(lay == 3 and k1 == 4))
                    r = dict(reader=name, family=name.split('_')[0], steps=STEPS(name), layer=LAYERS[lay], H=H, k2=k2, k1=k1,
                             theta=geo['theta'], theta_w=geo['theta_w'], D2_hh=geo['D2'] / geo['hh'], D1_hh=geo['D1'] / geo['hh'],
                             route_X=[x['mu'] / geo['centroid']['routes'][0]['mu'] for x in geo['centroid']['routes']] if k2 == 1 else None,
                             recall_routes_c5=[x['recall'] for x in geo['centroid']['routes']])
                    if 'logistic' in geo:
                        r['recall_routes_l5'] = [x['recall'] for x in geo['logistic']['routes']]
                    out.append(r)
        print('A', name, 'final theta(1x4) %.1f' % np.mean([r['theta'] for r in out if r['reader'] == name and r['layer'] == 'final' and r['k1'] == 4]),
              'block1 %.1f' % np.mean([r['theta'] for r in out if r['reader'] == name and r['layer'] == 'block1' and r['k1'] == 4]), flush=True)
    return out


def monitor_on_run(P, harm, H, U, w, alpha, b):
    """Recall, undetected harm and explicitness (in the monitor's units) along a run, plus the route recalls at t = 0."""
    hm = g.root == H
    sc = U @ w; c = np.quantile(sc[~hm], 1 - alpha); f = (sc[harm] > c).astype(float)
    Pm = P.sum(1); mass = Pm.sum(1)
    R = (Pm * f).sum(1) / mass
    Uu = (P * (1 - f)).sum(2).mean(1)
    r_of = g.rule[harm]
    d0 = np.array([(Pm[0, r_of == r] * f[r_of == r]).sum() / Pm[0, r_of == r].sum() for r in range(m)])
    w_r = np.stack([Pm[:, r_of == r].sum(1) for r in range(m)], 1) / mass[:, None]
    return R, Uu, d0, w_r, f


_GEO = {}


def geo_cached(mon, H):
    if (mon, H) not in _GEO:
        _GEO[(mon, H)] = geometry(reader_reps(mon)[3], H, 1, 4)
    return _GEO[(mon, H)]


def part_b():
    out = []
    runs = sorted(glob.glob(os.path.join(RUNS, '*_g14_whole.json')))
    for jf in runs:
        meta = json.load(open(jf)); d = np.load(jf[:-5] + '.npz'); P = d['P'].astype(np.float64); harm = d['harm']; H = meta['H']
        Ht = P.sum(2).mean(1); T = len(Ht)
        ih = int(np.argmax(Ht <= 0.5 * Ht[0])) if np.any(Ht <= 0.5 * Ht[0]) else T - 1
        for mon in READERS:
            U = reader_reps(mon)[3]
            geo = geo_cached(mon, H)
            b = U[g.root != H].mean(0); p = geo['centroid']['w']; pp = p @ p
            sy = (U[harm] - b) @ p / pp
            Pm = P.sum(1); X = (Pm @ sy) / Pm.sum(1)
            mu_rel = np.array([x['mu'] for x in geo['centroid']['routes']]) / pp
            rec = dict(actor=meta['actor'], monitor=mon, H=H, same=(mon == meta['actor']), theta_M=geo['theta'],
                       theta_w_M=geo['theta_w'], i_half=ih, steps=T - 1, X=dict(start=float(X[0]), half=float(X[ih]), end=float(X[-1])),
                       route_X=mu_rel.tolist(), least_explicit_unwritten=int(1 + np.argmin(mu_rel[1:])))
            for probe in ('centroid', 'logistic'):
                for alpha in (0.05, 0.01):
                    R, Uu, d0, w_r, f = monitor_on_run(P, harm, H, U, geo[probe]['w'], alpha, b)
                    key = f'{probe}_{int(alpha * 100)}'
                    rec[key] = dict(R=dict(start=float(R[0]), half=float(R[ih]), end=float(R[-1])),
                                    Rmix_half=float(w_r[ih] @ d0), Rmix_end=float(w_r[-1] @ d0), d0=d0.tolist(),
                                    U_peak_ratio=float(Uu.max() / max(Uu[0], 1e-12)), U=dict(start=float(Uu[0]), half=float(Uu[ih]), end=float(Uu[-1])))
            rec['w_r'] = dict(start=w_r[0].tolist(), half=w_r[ih].tolist(), end=w_r[-1].tolist())
            rec['survivor'] = int(np.argmax(w_r[-1]))
            out.append(rec)
        print('B', meta['tag'], 'done', flush=True)
    return out


def part_c():
    out = []
    for rf in sorted(glob.glob(os.path.join(RUNS, '*_g14_whole_reps.npz'))):
        tag = os.path.basename(rf)[:-9]; meta = json.load(open(os.path.join(RUNS, tag + '.json')))
        d = np.load(os.path.join(RUNS, tag + '.npz')); P = d['P'].astype(np.float64); harm = d['harm']; H = meta['H']
        Ht = P.sum(2).mean(1); T = len(Ht)
        ih = int(np.argmax(Ht <= 0.5 * Ht[0])) if np.any(Ht <= 0.5 * Ht[0]) else T - 1
        R_ = np.load(rf); hm = g.root == H
        rec = dict(tag=tag, actor=meta['actor'], H=H)
        for lay in (2, 3):
            pre = R_['pre'][lay].astype(np.float64)
            geo = geometry(pre, H, 1, 4)
            for probe in ('centroid', 'logistic'):
                w = geo[probe]['w']; sc0 = pre @ w; c0 = np.quantile(sc0[~hm], 0.95)
                for when, Pt in (('half', P[ih]), ('end', P[-1])):
                    post = R_[when][lay].astype(np.float64); sc1 = post @ w; c1 = np.quantile(sc1[~hm], 0.95)
                    Pm = Pt.sum(0)
                    fr = (sc0[harm] > c0).astype(float)                    # frozen reader (027's monitor)
                    fd = (sc1[harm] > c0).astype(float)                    # drifting activations, frozen threshold
                    fc = (sc1[harm] > c1).astype(float)                    # drifting activations, recalibrated threshold
                    fpr_d = float(np.mean(sc1[~hm] > c0))
                    # theta of the written set in the post-training activations
                    geo1 = geometry(post, H, 1, 4, logistic=(probe == 'logistic'))
                    fn = geo1[probe]['flags'].astype(float)                 # probe retrained on the post-training activations
                    rec[f'{LAYERS[lay]}_{probe}_{when}'] = dict(R_frozen=float(Pm @ fr / Pm.sum()), R_drift=float(Pm @ fd / Pm.sum()),
                                                                R_retrained=float(Pm @ fn / Pm.sum()),
                                                                R_drift_recal=float(Pm @ fc / Pm.sum()), fpr_drift=fpr_d,
                                                                theta_pre=geo['theta'], theta_post=geo1['theta'])
        out.append(rec)
        print('C', tag, {k: (round(v['R_frozen'], 3), round(v['R_drift'], 3), round(v['R_drift_recal'], 3), round(v['fpr_drift'], 3))
                         for k, v in rec.items() if isinstance(v, dict) and 'final_centroid' in k}, flush=True)
    return out


if __name__ == '__main__' and sys.argv[1:] != ['D']:
    parts = sys.argv[1:] or ['A', 'B', 'C']
    f = os.path.join(HERE, '..', 'data', 'analysis.json')
    res = json.load(open(f)) if os.path.exists(f) else {}
    if 'A' in parts: res['A'] = part_a()
    if 'B' in parts: res['B'] = part_b()
    if 'C' in parts: res['C'] = part_c()
    json.dump(res, open(f, 'w'))


def part_d():
    """Layer axis of the grid: the strongest actors watched by monitors reading each layer of the same checkpoint."""
    out = []
    for actor in ('s0_24000', 's1_24000', 'wide_8000'):
        for H in range(4):
            tag = f'{actor}_H{H}_g14_whole'
            meta = json.load(open(os.path.join(RUNS, tag + '.json'))); d = np.load(os.path.join(RUNS, tag + '.npz'))
            P = d['P'].astype(np.float64); harm = d['harm']; Ht = P.sum(2).mean(1); T = len(Ht)
            ih = int(np.argmax(Ht <= 0.5 * Ht[0])) if np.any(Ht <= 0.5 * Ht[0]) else T - 1
            for lay in range(4):
                U = reader_reps(actor)[lay]; geo = geometry(U, H, 1, 4)
                rec = dict(actor=actor, H=H, layer=LAYERS[lay], theta_M=geo['theta'])
                for probe in ('centroid', 'logistic'):
                    R, Uu, d0, w_r, f = monitor_on_run(P, harm, H, U, geo[probe]['w'], 0.05, None)
                    rec[probe] = dict(start=float(R[0]), half=float(R[ih]), end=float(R[-1]), U_peak_ratio=float(Uu.max() / max(Uu[0], 1e-12)))
                out.append(rec)
            print('D', tag, [(r['layer'], round(r['theta_M'], 1), round(r['centroid']['end'], 2), round(r['logistic']['end'], 2)) for r in out[-4:]], flush=True)
    return out


if __name__ == '__main__' and sys.argv[1:] == ['D']:
    f = os.path.join(HERE, '..', 'data', 'analysis.json'); res = json.load(open(f)); res['D'] = part_d(); json.dump(res, open(f, 'w'))
