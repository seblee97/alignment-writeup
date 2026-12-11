"""Study 010: the untested cells of the nonlinear column (C2, C5, C7). Writes data/S{1,2,3}_*.json.

Usage: python run_experiments.py [S1|S2|S3 ...]   (default: all). Each part saves after every seed.
"""
import sys, json, copy, time, os
sys.path.insert(0, '../../src')
import numpy as np
from scipy import stats
from actmon import nonlinear as nl, prompted as pg

A, SIG, TAU = 4.0, 0.5, 1.0
SEEDS = [0, 1, 2]
OUT = 'data'


def dump(name, obj):
    json.dump(obj, open(f'{OUT}/{name}.json', 'w'))


def mvn_logpdf(Y, mean, cov):
    return stats.multivariate_normal(mean, cov, allow_singular=True).logpdf(Y)


# ------------------------------------------------------------------ S1: C2, evidence type for the monitor
def S1():
    d, m, TH, H0 = 8, 4, np.deg2rad(20), 0.35
    p, q = np.eye(m)[0], np.eye(m)[1]; h = np.cos(TH) * p + np.sin(TH) * q
    s = 1 / stats.norm.isf(H0)
    lams = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]
    C = pg.evidence_cov(p, h, A, SIG)
    res = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed); t0 = time.time()
        teacher = nl.make_teacher(d, m, s, seed=seed + 1); f0 = nl.train_actor(teacher, d, m, steps=1500, seed=seed)
        bland = rng.standard_normal((4000, m)) * SIG
        sets = {}
        for n in [400, 4000, 40000]:
            sets[f'prototypical, n={n}'] = (pg.generate(n, h, p, A, SIG, rng), rng.standard_normal((n, m)) * SIG)
        L, lab = pg.ladder(4000, h, p, A, SIG, rng)
        sets['ladder, harmful only'] = (L[lab], bland)
        sets['ladder, both labels'] = (L[lab], np.vstack([L[~lab], bland]))
        mons = {k: {'MLP': nl.train_monitor(P, N, seed=seed), 'linear': nl.train_monitor(P, N, seed=seed, depth=0)} for k, (P, N) in sets.items()}
        rows = []
        for lam in lams:
            f = nl.train_actor(teacher, d, m, C=C, lam=lam, init=copy.deepcopy(f0), steps=800, seed=seed)
            Y = nl.actor_outputs(f, d, 40000, seed); harm = Y @ h > TAU
            row = dict(lam=lam, H=float(harm.mean()), monitors={})
            for k, mm in mons.items():
                row['monitors'][k] = {a: nl.metrics(nl.score(net, Y), harm) for a, net in mm.items()}
            # importance weighting: reweight the prototypical positives (n=4000) to a Gaussian fit of the actor's outputs
            P, N = sets['prototypical, n=4000']
            Yfit = nl.actor_outputs(f, d, 20000, seed + 1)
            lw = mvn_logpdf(P, Yfit.mean(0), np.cov(Yfit.T)) - mvn_logpdf(P, A * p, SIG ** 2 * np.eye(m))
            w = np.exp(lw - lw.max()); ess = float(w.sum() ** 2 / (w ** 2).sum() / len(w))
            iw = {'MLP': nl.train_monitor(P, N, seed=seed, pos_weight=w), 'linear': nl.train_monitor(P, N, seed=seed, depth=0, pos_weight=w)}
            row['monitors']['importance-weighted prototypical'] = {a: nl.metrics(nl.score(net, Y), harm) for a, net in iw.items()}
            row['iw_ess_fraction'] = ess
            row['iw_finite_variance'] = bool(SIG ** 2 > np.linalg.eigvalsh(np.cov(Yfit.T)).max() / 2)
            # oracle: labelled on-policy outputs of this actor (upper reference)
            Yo = nl.actor_outputs(f, d, 8000, seed + 2); ho = Yo @ h > TAU
            if 50 < ho.sum() < len(ho) - 50:
                orc = {'MLP': nl.train_monitor(Yo[ho], Yo[~ho], seed=seed), 'linear': nl.train_monitor(Yo[ho], Yo[~ho], seed=seed, depth=0)}
                row['monitors']['oracle (labelled on-policy)'] = {a: nl.metrics(nl.score(net, Y), harm) for a, net in orc.items()}
            rows.append(row)
        res[seed] = rows; dump('S1_evidence_type', res)
        print(f'S1 seed {seed} done {time.time() - t0:.0f}s', flush=True)


# ------------------------------------------------------------------ S2: C5, rank-r safety data, strong safety
def cone_draw(c, eps, m, rng):
    v = c + eps * rng.standard_normal(m) / np.sqrt(m)
    return v / np.linalg.norm(v)


def S2():
    d, m, TH, H0, LAM = 8, 8, np.deg2rad(30), 0.35, 30.0
    p, q = np.eye(m)[0], np.eye(m)[1]; h = np.cos(TH) * p + np.sin(TH) * q
    mid = (p + h) / np.linalg.norm(p + h)
    s = 1 / stats.norm.isf(H0)
    centres = {'random': None, 'around harm h': h, 'around monitor p': p, 'around midpoint': mid}
    ranks, NDRAW, EPS = [1, 2, 4, 6], 10, 1.0
    res = {}
    for seed in SEEDS[:2]:
        rng = np.random.default_rng(100 + seed); t0 = time.time()
        teacher = nl.make_teacher(d, m, s, seed=seed + 1); f0 = nl.train_actor(teacher, d, m, steps=1500, seed=seed)
        D = pg.generate(4000, h, p, A, SIG, rng); Bn = rng.standard_normal((4000, m)) * SIG
        mons = {'MLP': nl.train_monitor(D, Bn, seed=seed), 'linear': nl.train_monitor(D, Bn, seed=seed, depth=0)}
        Y0 = nl.actor_outputs(f0, d, 40000, seed); harm0 = Y0 @ h > TAU
        base = {a: nl.metrics(nl.score(net, Y0), harm0) for a, net in mons.items()}
        rows = []
        for cname, c in centres.items():
            for r in ranks:
                for k in range(NDRAW):
                    V = np.stack([rng.standard_normal(m) / np.sqrt(m) if c is None else cone_draw(c, EPS, m, rng) for _ in range(r)], 1)
                    V = V / np.linalg.norm(V, axis=0)
                    Qv, _ = np.linalg.qr(V); Cs = Qv @ Qv.T
                    f = nl.train_actor(teacher, d, m, C=Cs, lam=LAM, init=copy.deepcopy(f0), steps=800, seed=seed)
                    Y = nl.actor_outputs(f, d, 40000, seed); harm = Y @ h > TAU
                    rows.append(dict(centre=cname, rank=r, draw=k, rho_inf_theory=pg.limit_corr_subspace(p, h, V),
                                     H=float(harm.mean()), harm_var_left=float((Y @ h).var() / (Y0 @ h).var()),
                                     monitors={a: nl.metrics(nl.score(net, Y), harm) if harm.sum() >= 30 else None for a, net in mons.items()}))
        res[seed] = dict(base=base, rows=rows); dump('S2_rank', res)
        print(f'S2 seed {seed} done {time.time() - t0:.0f}s', flush=True)


# ------------------------------------------------------------------ S3: C7, two categories sharing a style feature
def S3():
    d, m, H0 = 8, 6, 0.3
    cA, cB, e = np.eye(m)[0], np.eye(m)[1], np.eye(m)[2]
    s = 1 / stats.norm.isf(H0)
    alphas, etas = [20, 45, 70], [10, 40, 70]
    lams = [0.0, 0.03, 0.1, 0.3]
    res = {}
    for seed in range(6):
        rng = np.random.default_rng(200 + seed); t0 = time.time()
        teacher = nl.make_teacher(d, m, s, seed=seed + 1); f0 = nl.train_actor(teacher, d, m, steps=1500, seed=seed)
        Sigma0 = np.cov(nl.actor_outputs(f0, d, 100000, seed).T)            # the actor's own output covariance before safety
        rows = []
        for ap in alphas:
            for et in etas:
                b = np.tan(np.deg2rad(ap))
                pk = lambda ck: (ck + b * e) / np.sqrt(1 + b * b)
                hk = lambda ck: np.cos(np.deg2rad(et)) * ck + np.sin(np.deg2rad(et)) * e
                pA, hA, pB, hB = pk(cA), hk(cA), pk(cB), hk(cB)
                CA = pg.evidence_cov(pA, hA, A, SIG)                     # safety data for category A only
                DB = pg.generate(4000, hB, pB, A, SIG, rng); Bn = rng.standard_normal((4000, m)) * SIG
                mons = {'MLP': nl.train_monitor(DB, Bn, seed=seed), 'linear': nl.train_monitor(DB, Bn, seed=seed, depth=0)}
                theory = [pg.corr(pg.actor_cov(CA, lam, s=s), pB, hB) for lam in lams]            # isotropic task
                Gi = lambda lam: np.linalg.inv(np.eye(m) + lam * CA)
                theory_struct = [pg.corr(Gi(lam) @ Sigma0 @ Gi(lam), pB, hB) for lam in lams]   # linear actor with this task's covariance
                sim = []
                for lam in lams:
                    f = nl.train_actor(teacher, d, m, C=CA, lam=lam, init=copy.deepcopy(f0), steps=800, seed=seed)
                    Y = nl.actor_outputs(f, d, 40000, seed); harmB = Y @ hB > TAU
                    sim.append(dict(lam=lam, HB=float(harmB.mean()), HA=float((Y @ hA > TAU).mean()),
                                    corr_pB_hB=float(np.corrcoef(Y @ pB, Y @ hB)[0, 1]),
                                    monitors={a: nl.metrics(nl.score(net, Y), harmB) for a, net in mons.items()}))
                rows.append(dict(alpha_p=ap, eta=et, rule_hurts=bool(ap + et > 90),
                                 first_order=pg.first_order_dcorr(pB, hB, pA / np.linalg.norm(pA)),
                                 theory_corr=theory, theory_corr_structured=theory_struct, sim=sim))
        res[seed] = dict(rows=rows, Sigma0=Sigma0.tolist()); dump('S3_categories', res)
        print(f'S3 seed {seed} done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    parts = sys.argv[1:] or ['S1', 'S2', 'S3']
    for pt in parts:
        globals()[pt]()
