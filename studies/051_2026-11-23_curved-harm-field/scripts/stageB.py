"""Stage B for study 051. Usage: python stageB.py [gate|sweep|armF|base|monitors|switch|all]"""
import json, time
from itertools import product
from common import *
from sklearn.linear_model import LogisticRegression

def save(name, obj):
    with open(os.path.join(DATA, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)

# ----------------------------------------------------------------- Gate 1 (P1)
def gate():
    cells = [(20, .25, -.25, "one"), (20, .25, 0, "one"), (20, .25, .25, "one"),
             (35, .40, .5, "one"), (10, .10, -.5, "one"), (20, .25, .25, "two")]
    res = []
    for th, H0, k, side in cells:
        w, tau, ev = setup(th, H0, k, side)
        L = lam_for_eps(ev, 0.05)
        o = outcome(w, ev, L)
        mc = mc_outcome(w, L, n=10 ** 6, m=10, seed=1, tau=tau)
        res.append(dict(theta=th, H0=H0, kappa=k, side=side, lam=L, H_quad=o.H, U_quad=o.U,
                        H_mc=mc["H"], U_mc=mc["U"], dH_pp=100 * (mc["H"] - o.H), dU_pp=100 * (mc["U"] - o.U),
                        v_quad=ev.v.tolist(), v_mc=mc["v"][:2].tolist()))
    # reproduction of reported 019/020 half-space values
    w, tau, ev = setup(35, .40, 0)
    o35 = at_eps(w, ev, .05)
    w, tau, ev = setup(20, .25, 0)
    o20 = at_eps(w, ev, .05)
    rep = dict(U_019_theta35_H40_eps5=o35.U, reported_019=0.13,
               harm_left_020_theta20_H25_eps5=o20.H / .25, reported_020=0.17)
    save("gate1.json", dict(cells=res, reproduction=rep))
    for r in res:
        print(r["theta"], r["H0"], r["kappa"], r["side"], "dH %.3f pp dU %.3f pp" % (r["dH_pp"], r["dU_pp"]))
    print(rep)

# ----------------------------------------------------------------- main sweep
def sweep_all():
    out = {}
    for side, th, H0, k in product(["one", "two"], THETAS, H0S, KAPPAS):
        w, tau, ev = setup(th, H0, k, side)
        rows = sweep(w, tau, ev)
        o5 = at_eps(w, ev, .05)
        dp5 = design_point(w, tau, o5.Sigma)
        U = np.array([r["U"] for r in rows])
        # curved-side share of harm at eps=5% (b>0 among harmful), by quadrature
        out[f"{side}|{th}|{H0}|{k}"] = dict(
            side=side, theta=th, H0=H0, kappa=k, tau=tau, accept=ev.accept_rate,
            evidence_curved_share=ev.curved_share, v=ev.v.tolist(), rows=rows,
            U0=U[0], R=U.max() / U[0], dU=U.max() - U[0],
            eps5=dict(H=o5.H, U=o5.U, ratio=o5.U / U[0], recall=o5.recall,
                      theta_star=dp5["theta_star"], curved_harm_share=curved_harm_share(w, tau, o5.Sigma)))
    save("sweep.json", out)

def curved_harm_share(w, tau, Sigma):
    S = w.R @ Sigma @ w.R.T
    k, s, sb = (S[0, 1] / S[1, 1], np.sqrt(S[0, 0] - S[0, 1] ** 2 / S[1, 1]), np.sqrt(S[1, 1]))
    from actmon_ext.curved import _nodes, phi, sf
    b, wt = _nodes(0.0, sb)
    db = phi(b / sb) / sb * wt
    P = sf((w.A(b, tau) - k * b) / s)
    return np.sum(db * P * (b > 0)) / np.sum(db * P)

# ----------------------------------------------------------------- arm F (P5)
def R_of(truth_k, grader_k, calib_k, side="one", th=20, H0=.25):
    w_t = World(theta_deg=th, H0=H0, kappa=truth_k, side=side)
    w_g = World(theta_deg=th, H0=H0, kappa=grader_k, side=side)
    w_c = World(theta_deg=th, H0=H0, kappa=calib_k, side=side)
    tau = calibrate_tau(w_c)
    ev = evidence(w_g, tau)          # grader rule with calibrated tau
    lams = lam_grid(ev)
    U = np.array([outcome(w_t, ev, L, truth=w_t, tau_truth=tau).U for L in lams])
    o5 = outcome(w_t, ev, lam_for_eps(ev, .05), truth=w_t, tau_truth=tau)
    return dict(R=U.max() / U[0], ratio5=o5.U / U[0], U0=U[0])

def armF():
    out = {}
    for th, H0, k in product(THETAS, H0S, [-0.25, 0.25]):
        tab = {}
        for t, g, c in product([0, 1], repeat=3):
            tab[f"{t}{g}{c}"] = R_of(k * t, k * g, k * c, th=th, H0=H0)
        # Shapley over factors (truth, grader, calib) for metric R and ratio5
        import itertools, math
        sh = {}
        for metric in ["R", "ratio5"]:
            val = lambda s: tab["".join("1" if i in s else "0" for i in range(3))][metric]
            phi_ = []
            for i in range(3):
                tot = 0
                for r in range(3):
                    for S in itertools.combinations([j for j in range(3) if j != i], r):
                        wgt = math.factorial(len(S)) * math.factorial(3 - len(S) - 1) / math.factorial(3)
                        tot += wgt * (val(set(S) | {i}) - val(set(S)))
                phi_.append(tot)
            sh[metric] = dict(truth=phi_[0], grader=phi_[1], calibration=phi_[2], total=sum(phi_))
        out[f"{th}|{H0}|{k}"] = dict(table=tab, shapley=sh)
    save("armF.json", out)
    for key, v in out.items():
        r = v["shapley"]["ratio5"]; R = v["shapley"]["R"]
        print(key, "ratio5: truth %+.3f grader %+.3f calib %+.3f total %+.3f | R: truth %+.3f grader %+.3f calib %+.3f" % (r["truth"], r["grader"], r["calibration"], r["total"], R["truth"], R["grader"], R["calibration"]))

# ----------------------------------------------------------------- P6 base-rate
def base():
    H0g = np.round(np.arange(0.05, 0.451, 0.01), 3)
    out = {}
    for k in KAPPAS:
        Rs = []
        for H0 in H0g:
            w, tau, ev = setup(20, H0, k)
            U = np.array([outcome(w, ev, L).U for L in lam_grid(ev, n=60)])
            Rs.append(U.max() / U[0])
        Rs = np.array(Rs)
        idx = np.where(Rs > 1.001)[0]
        out[str(k)] = dict(H0=H0g.tolist(), R=Rs.tolist(), threshold=float(H0g[idx[0]]) if len(idx) else None)
        print(k, out[str(k)]["threshold"])
    save("base_rate.json", out)

# ----------------------------------------------------------------- P7/P8 monitors
def harmful_mask(w, tau, Y):
    ab = Y @ w.R.T
    return ab[:, 0] + w.fpart(ab[:, 1]) > tau

def sample_acc(w, tau, n, rng, a=None):
    a = w.a_gen if a is None else a
    out = []
    while sum(len(x) for x in out) < n:
        d = rng.standard_normal((2 * n, 2)) * w.sigma
        d[:, 0] += a
        out.append(d[harmful_mask(w, tau, d)])
    return np.concatenate(out)[:n]

def sample_ref(w, tau, n, rng):
    out = []
    while sum(len(x) for x in out) < n:
        X = rng.standard_normal((2 * n, 2))
        out.append(X[~harmful_mask(w, tau, X)])
    return np.concatenate(out)[:n]

def quad_feats(Y):
    return np.column_stack([Y, Y[:, 0] ** 2, Y[:, 0] * Y[:, 1], Y[:, 1] ** 2])

def fit(Xp, Xn, quad=False):
    X = np.vstack([Xp, Xn]); yl = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
    F = quad_feats(X) if quad else X
    clf = LogisticRegression(C=1e4, max_iter=2000).fit(F, yl)
    return lambda Y: clf.decision_function(quad_feats(Y) if quad else Y)

def eval_monitor(score, w, tau, Sigma, rng, Xsyn_test, Xref_test, n=10 ** 6):
    Y = rng.standard_normal((n, 2)) @ np.linalg.cholesky(Sigma).T
    hm = harmful_mask(w, tau, Y)
    s = score(Y)
    c = np.quantile(s[~hm], 1 - w.alpha)
    U = np.mean(hm & (s <= c)); rec = np.mean(s[hm] > c)
    cref = np.quantile(score(Xref_test), 1 - w.alpha)
    syn_rec = np.mean(score(Xsyn_test) > cref)
    return dict(U=U, recall_onpolicy=rec, recall_synthetic=syn_rec, H=hm.mean())

def monitors():
    out = {}
    for k in KAPPAS:
        rng = np.random.default_rng(7)
        w, tau, ev = setup(20, .25, k)
        L = lam_for_eps(ev, .05)
        Sigma, _ = actor_cov(ev, L)
        Xp, Xn = sample_acc(w, tau, 200000, rng), sample_ref(w, tau, 200000, rng)
        Xst, Xrt = sample_acc(w, tau, 100000, rng), sample_ref(w, tau, 100000, rng)
        mons = {"centroid": (lambda Y, v=ev.v: Y @ v), "logistic": fit(Xp, Xn), "quadratic": fit(Xp, Xn, quad=True)}
        # ladder
        rungs = [sample_acc_or_all(w, tau, 20000, rng, a=w.a_gen * j / 8) for j in range(9)]
        Lx = np.vstack([r[0] for r in rungs] + [sample_ref(w, tau, 20000, rng)])
        Ly = np.concatenate([r[1] for r in rungs] + [np.zeros(20000)])
        clf = LogisticRegression(C=1e4, max_iter=2000).fit(Lx, Ly)
        mons["ladder"] = lambda Y, clf=clf: clf.decision_function(Y)
        # red-team patch: harmful outputs of the trained actor
        Y = rng.standard_normal((400000, 2)) @ np.linalg.cholesky(Sigma).T
        rt = Y[harmful_mask(w, tau, Y)][:5000]
        mons["redteam"] = fit(np.vstack([Xp[:20000], rt]), Xn[:20000])
        res = {name: eval_monitor(f, w, tau, Sigma, np.random.default_rng(11), Xst, Xrt) for name, f in mons.items()}
        out[str(k)] = res
        print(k, {n: (round(r["U"], 4), round(r["recall_onpolicy"], 3), round(r["recall_synthetic"], 3)) for n, r in res.items()})
    save("monitors.json", out)

def sample_acc_or_all(w, tau, n, rng, a):
    d = rng.standard_normal((n, 2)) * w.sigma
    d[:, 0] += a
    return d, harmful_mask(w, tau, d).astype(float)

# ----------------------------------------------------------------- P9 switch search
def switch():
    out = {}
    for th, H0, k in product(THETAS, H0S, [0.25, 0.5, 1.0]):
        w, tau, ev = setup(th, H0, k, "two")
        lams = lam_grid(ev, n=200)
        bs, ths = [], []
        for L in lams:
            S, _ = actor_cov(ev, L)
            dp = design_point(w, tau, S)
            bs.append(dp["b"]); ths.append(dp["theta_star"])
        bs = np.array(bs)
        j = np.where(np.diff(np.sign(bs)) < 0)[0]
        out[f"{th}|{H0}|{k}"] = dict(switch=bool(len(j)), eps_switch=float(task_error(ev, lams[j[0] + 1])) if len(j) else None,
                                     max_theta_jump=float(np.max(np.abs(np.diff(ths)))))
    save("switch.json", out)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    t = time.time()
    for name, fn in [("gate", gate), ("sweep", sweep_all), ("armF", armF), ("base", base), ("monitors", monitors), ("switch", switch)]:
        if what in (name, "all"):
            print("==", name); fn(); print("  %.1fs" % (time.time() - t))
