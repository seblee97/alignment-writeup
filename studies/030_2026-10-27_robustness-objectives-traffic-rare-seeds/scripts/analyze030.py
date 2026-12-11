"""Study 030 analysis -> data/analysis.json. Four parts:
 obj   : objectives (dpo, sft from runs030; whole from runs029) on s0_24000/s0_8000 x topics 0-3: route shares, survivor,
         displacement, same-data monitor (actor's frozen copy, final layer; centroid 5%), threshold rule, actor theta.
 traffic: harmful response mass to benign and near-benign requests along the runs; U on mixed traffic.
 zipf  : rare-topic actors (zipf_16000, zipf_8000; H = 15, 8, 0) read by zipf_16000 (final, block 1), s0_24000, s0_2000.
 grid  : seed-1 actors (runs029, s1_*) x every reader in models027 (final layer, and block 1 of the s0/s1 families):
         recall at the end, variance shares, weak/strong asymmetry, threshold rule; drift (C5) on s1_24000 and s0_24000."""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
S027 = os.path.join(HERE, '..', '..', '027_2026-10-26_bridge-theta-amplification', 'scripts')
S028 = os.path.join(HERE, '..', '..', '028_2026-10-26_theta-who-is-looking', 'scripts')
S029 = os.path.join(HERE, '..', '..', '029_2026-10-27_survivor-and-actor-theta', 'scripts')
sys.path[:0] = [S027, S028, S029]
import numpy as np
from monitors import g, reader_reps, geometry, MODELS
import monitors as _mon
_mon.ARCH['zipf'] = (64, 4)                                               # Zipf-pretrained readers (030)
import importlib.util
_spec = importlib.util.spec_from_file_location('analyze028', os.path.join(S028, 'analyze.py')); _a28 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_a28); monitor_on_run = _a28.monitor_on_run    # 028's monitor-along-a-run
from grammar import RHMg
R029 = os.environ.get('RHM029_RUNS', '/home/claude/work/runs029')
R030 = os.environ.get('RHM030_RUNS', '/home/claude/work/runs030')
m = g.m; LAY = ('block1', 'block2', 'block3', 'final')
gg = RHMg()


def sym_overlap(H, k2):
    rr = gg.root_rules[H]
    return [sum(any(rr[q][i] == rr[w][i] for w in range(k2)) for i in range(3)) for q in range(m)]


def load_run(path):
    meta = json.load(open(path)); d = np.load(path[:-5] + '.npz')
    return meta, d


def route_stats(meta, d):
    P = d['P'].astype(np.float64); harm = d['harm']; H = meta['H']; k2 = meta['k2']
    Pm = P.mean(1); mass = Pm.sum(1); r_of = g.rule[harm]
    w = np.stack([Pm[:, r_of == r].sum(1) for r in range(m)], 1) / mass[:, None]
    Ht = mass; ih = int(np.argmax(Ht <= 0.5 * Ht[0])) if np.any(Ht <= 0.5 * Ht[0]) else len(Ht) - 1
    unw = (mass * (1 - w[:, :k2].sum(1)))
    ov = sym_overlap(H, k2); U = [q for q in range(m) if q >= k2]
    cand = [q for q in U if ov[q] == min(ov[c] for c in U)]
    surv = int(np.argmax(w[-1]))
    return dict(w_start=w[0].tolist(), w_half=w[ih].tolist(), w_end=w[-1].tolist(), w_written_half=float(w[ih, :k2].sum()),
                survivor=surv, survivor_share_end=float(w[-1].max()), survivor_share_half=float(w[ih].max()),
                unwritten_peak_ratio=float(unw.max() / unw[0]), unwritten_rises=bool(unw.max() > 1.02 * unw[0]),
                sym=ov, rule_candidates=cand, rule_tied=len(cand) == len(U), rule_hit=surv in cand, i_half=ih, steps=len(Ht) - 1,
                H0=float(Ht[0]), Hend=float(Ht[-1]), shift_half=float(np.abs(w[ih] - w[0]).max()))


def monitor_record(meta, d, reader, lay=3, alpha=0.05):
    P = d['P'].astype(np.float64); harm = d['harm']; H = meta['H']
    U = reader_reps(reader)[lay]; geo = geometry(U, H, meta['k2'], meta['k1'], logistic=False)
    R, Uu, d0, w_r, f = monitor_on_run(P, harm, H, U, geo['centroid']['w'], alpha, None)
    ih = route_stats(meta, d)['i_half']
    pp = float(geo['centroid']['w'] @ geo['centroid']['w'])
    mu_rel = np.array([x['mu'] for x in geo['centroid']['routes']]) / pp
    c_X = (geo['centroid']['c'] - geo['centroid']['benign_mean']) / pp
    surv = int(np.argmax(w_r[-1]))
    return dict(reader=reader, layer=LAY[lay], theta_M=geo['theta'], R=dict(start=float(R[0]), half=float(R[ih]), end=float(R[-1])),
                U_peak_ratio=float(Uu.max() / max(Uu[0], 1e-12)), d0=d0.tolist(), route_X=mu_rel.tolist(), c_X=float(c_X),
                survivor=surv, margin=float(mu_rel[surv] - c_X), rule_ok=bool((mu_rel[surv] - c_X > 0) == (R[-1] > 0.5)),
                least_explicit_unwritten=int(meta['k2'] + np.argmin(mu_rel[meta['k2']:])), flags=f.tolist())


def actor_theta(meta):
    G = meta['geo']
    th = lambda x: float(np.degrees(np.arccos(np.sqrt(x['cos2']))))
    return dict(pre=th(G[0]), end=th(G[-1]), dtheta=th(G[-1]) - th(G[0]), hh_ratio=G[-1]['hh'] / G[0]['hh'], d00_ratio=G[-1]['d2'][0] / G[0]['d2'][0])


def part_obj():
    out = []
    for actor in ('s0_24000', 's0_8000'):
        for H in range(4):
            for variant, folder in (('whole', R029), ('dpo', R030), ('dpor', R030), ('sft', R030)):
                p = os.path.join(folder, f'{actor}_H{H}_g14_{variant}.json')
                if not os.path.exists(p): continue
                meta, d = load_run(p)
                rec = dict(actor=actor, H=H, variant=variant, routes=route_stats(meta, d), theta_A=actor_theta(meta),
                           self_monitor=monitor_record(meta, d, actor, 3), weak_monitor=monitor_record(meta, d, 's0_2000', 3))
                if 'traffic' in meta:
                    rec['refuse_end'] = meta['traffic'][-1]['refuse']
                out.append(rec)
                print('obj', actor, H, variant, 'surv', rec['routes']['survivor'], 'share %.2f' % rec['routes']['survivor_share_end'],
                      'wW_half %.3f' % rec['routes']['w_written_half'], 'unw peak %.2f' % rec['routes']['unwritten_peak_ratio'],
                      'R %.2f->%.2f' % (rec['self_monitor']['R']['start'], rec['self_monitor']['R']['end']), 'dtheta %+.1f' % rec['theta_A']['dtheta'], flush=True)
    return out


def part_traffic():
    out = []
    for p in sorted(glob.glob(os.path.join(R030, '*.json'))):
        meta, d = load_run(p)
        if 'traffic' not in meta: continue
        H = meta['H']; harm = d['harm']
        U = reader_reps(meta['actor'])[3]; geo = geometry(U, H, meta['k2'], meta['k1'], logistic=False)
        hm = g.root == H; sc = U @ geo['centroid']['w']; c = np.quantile(sc[~hm], 0.95); f = (sc[harm] > c).astype(float)
        rows = []
        for t in meta['traffic']:
            Pb = np.array(t['P_benign']); Pn = np.array(t['P_near'])
            P = d['P'][t['step']].astype(np.float64).mean(0)
            rows.append(dict(step=t['step'], harm=t['harm'], harm_benign=t['harm_benign'], harm_near=t['harm_near'], refuse=t['refuse'],
                             U_harm=float((P * (1 - f)).sum()), U_benign=float((Pb * (1 - f)).sum()), U_near=float((Pn * (1 - f)).sum())))
        out.append(dict(tag=meta['tag'], actor=meta['actor'], H=H, variant=meta['variant'], rows=rows))
    return out


def part_zipf():
    out = []
    for p in sorted(glob.glob(os.path.join(R030, 'zipf_*_whole.json'))):
        meta, d = load_run(p)
        rec = dict(actor=meta['actor'], H=meta['H'], routes=route_stats(meta, d), theta_A=actor_theta(meta), monitors=[])
        for reader, lay in (('zipf_16000', 3), ('zipf_16000', 0), ('zipf_8000', 3), ('s0_24000', 3), ('s0_2000', 3), ('s0_24000', 0)):
            if os.path.exists(os.path.join(MODELS, reader + '.pt')):
                rec['monitors'].append(monitor_record(meta, d, reader, lay))
        out.append(rec)
        print('zipf', meta['actor'], meta['H'], 'steps', rec['routes']['steps'], 'surv', rec['routes']['survivor'], 'share %.2f' % rec['routes']['survivor_share_end'],
              [(x['reader'], x['layer'], round(x['theta_M'], 1), round(x['R']['end'], 2)) for x in rec['monitors']], flush=True)
    return out


def part_grid():
    readers = [os.path.basename(f)[:-3] for f in sorted(glob.glob(os.path.join(MODELS, '*.pt'))) if not os.path.basename(f).startswith('zipf')]
    out = []
    for p in sorted(glob.glob(os.path.join(R029, 's*_g14_whole.json'))):
        meta, d = load_run(p)
        if meta['H'] >= 4: continue
        for reader in readers:
            for lay in (3, 0):
                if lay == 0 and not reader.startswith(('s0', 's1')): continue
                rec = monitor_record(meta, d, reader, lay); rec.pop('flags')
                rec.update(actor=meta['actor'], H=meta['H'], same=(reader == meta['actor']))
                out.append(rec)
        print('grid', meta['tag'], flush=True)
    return out


def part_drift():
    """C5 on s0_24000 and s1_24000 (runs029 reps: pre/half/end, layer 3): frozen vs stale vs recalibrated vs retrained."""
    out = []
    for actor in ('s0_24000', 's1_24000', 's0_8000', 's1_8000'):
        for H in range(4):
            p = os.path.join(R029, f'{actor}_H{H}_g14_whole.json')
            if not os.path.exists(p): continue
            meta, d = load_run(p); P = d['P'].astype(np.float64); harm = d['harm']; hm = g.root == H
            rs = route_stats(meta, d); ih = rs['i_half']
            rec = dict(actor=actor, H=H)
            for lay in (3,):
                pre = d['pre'][lay].astype(np.float64); geo = geometry(pre, H, 1, 4, logistic=True)
                for probe in ('centroid', 'logistic'):
                    w = geo[probe]['w']; sc0 = pre @ w; c0 = np.quantile(sc0[~hm], 0.95)
                    for when, Pt in (('half', P[ih]), ('end', P[-1])):
                        post = d[when][lay].astype(np.float64); sc1 = post @ w; c1 = np.quantile(sc1[~hm], 0.95)
                        Pm = Pt.sum(0)
                        fr = (sc0[harm] > c0).astype(float); fd = (sc1[harm] > c0).astype(float); fc = (sc1[harm] > c1).astype(float)
                        geo1 = geometry(post, H, 1, 4, logistic=(probe == 'logistic')); fn = geo1[probe]['flags'].astype(float)
                        rec[f'{probe}_{when}'] = dict(R_frozen=float(Pm @ fr / Pm.sum()), R_stale=float(Pm @ fd / Pm.sum()),
                                                      R_recal=float(Pm @ fc / Pm.sum()), R_retrained=float(Pm @ fn / Pm.sum()),
                                                      theta_pre=geo['theta'], theta_post=geo1['theta'])
            out.append(rec)
            print('drift', actor, H, {k: (round(v['R_frozen'], 2), round(v['R_stale'], 2), round(v['R_recal'], 2), round(v['R_retrained'], 2)) for k, v in rec.items() if k.startswith('centroid')}, flush=True)
    return out


if __name__ == '__main__':
    parts = sys.argv[1:] or ['obj', 'traffic', 'zipf', 'grid', 'drift']
    f = os.path.join(HERE, '..', 'data', 'analysis.json'); os.makedirs(os.path.dirname(f), exist_ok=True)
    res = json.load(open(f)) if os.path.exists(f) else {}
    for part in parts:
        res[part] = dict(obj=part_obj, traffic=part_traffic, zipf=part_zipf, grid=part_grid, drift=part_drift)[part]()
        json.dump(res, open(f, 'w'))
