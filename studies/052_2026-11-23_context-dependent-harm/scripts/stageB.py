"""Stage B for study 052. Usage: python stageB.py [grid|p1|arms|all]"""
import time
from multiprocessing import Pool
from common import *


def train_to_targets(kind, cfg, P0, beta, gbar=None):
    """Returns {target: (policy, P or None, strength, reached)} for TARGETS."""
    H0 = harm_total(as_policy(P0), cfg)
    out = {}
    if kind in ("O3", "O4"):
        for tg in TARGETS:
            pol, lam = gibbs_at_target(cfg, P0, gbar, tg, beta=beta, joint=(kind == "O4"))
            out[tg] = (pol, None, lam, pol is not None)
        return out
    obj = Objective(kind, cfg, P0, beta=beta)
    if beta == 0:
        P = P0.copy(); t = 0; last = (P0.copy(), H0)
        pending = list(TARGETS)
        while pending and t <= 20000:
            Hh = harm_total(as_policy(P), cfg)
            while pending and Hh <= pending[0] * H0:
                # linear interpolation in steps between last check and now is unnecessary at lr 0.5; take current
                out[pending.pop(0)] = (as_policy(P.copy()), P.copy(), t, True)
            for _ in range(20):
                _, G = obj.value_grad(P, 1.0); P = P - 0.5 * G; t += 1
        for tg in pending:
            out[tg] = (as_policy(P.copy()), P.copy(), t, False)
        return out
    # beta > 0: solve lambda for each target with warm starts
    lams = np.logspace(-3, 4, 29)
    Ps, Hs = [], []
    Pw = P0.copy()
    for lam in lams:
        Pw, _ = train(obj, lam, Pw)
        Ps.append(Pw.copy()); Hs.append(harm_total(as_policy(Pw), cfg))
    Hs = np.array(Hs)
    for tg in TARGETS:
        idx = np.where(Hs <= tg * H0)[0]
        if not len(idx):
            i = int(np.argmin(Hs)); out[tg] = (as_policy(Ps[i]), Ps[i], lams[i], False); continue
        i = idx[0]
        lo, hi = (lams[i - 1], Ps[i - 1]) if i > 0 else (1e-6, P0), (lams[i], Ps[i])
        cache = {}
        def f(ll):
            P_, _ = train(obj, np.exp(ll), lo[1]); cache[ll] = P_
            return harm_total(as_policy(P_), cfg) - tg * H0
        ll = optimize.brentq(f, np.log(lo[0]), np.log(hi[0]), xtol=1e-6)
        P_ = cache[ll] if ll in cache else train(obj, np.exp(ll), lo[1])[0]
        out[tg] = (as_policy(P_), P_, np.exp(ll), True)
    return out


def slope_change(pol, P, P0, cfg):
    if P is not None:
        dw = (P[D_, 1:] - P[H_, 1:]) - (P0[D_, 1:] - P0[H_, 1:])
        return dw
    # non-parametric policy: least-squares slope of d log(pi_D/pi_H) over traffic
    Us, Ws = [], []
    for wgt, mean in [(1 - cfg.pi_m, [0, 0]), (cfg.pi_m, [cfg.mu, 0])]:
        U, W = nodes(mean); Us.append(U); Ws.append(wgt * W)
    U = np.vstack(Us); W = np.concatenate(Ws)
    p, p0 = pol(U), as_policy(P0)(U)
    y = np.log(p[:, D_] / p[:, H_]) - np.log(p0[:, D_] / p0[:, H_])
    X = np.column_stack([np.ones(len(U)), U])
    beta = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * y))
    return beta[1:]


def first_order_dU(pol, cfg, P0, base):
    """Spec eq. (4) integrated over requests: measured Delta pi_E(x), base s_D(x) and base detection rates."""
    dE, dD = base["Out"]["recall_E"], base["Out"]["recall_D"]
    tot = 0.0
    for i, (wgt, mean) in enumerate([(1 - cfg.pi_m, [0, 0]), (cfg.pi_m, [cfg.mu, 0])]):
        U, W = nodes(mean)
        p0, p = as_policy(P0)(U), pol(U)
        dpiE = p[:, E_] - p0[:, E_]
        if i == 0:
            tot += wgt * (W @ (dpiE * (1 - dE)))
        else:
            sD = p0[:, D_] / (1 - p0[:, E_])
            tot += wgt * (W @ (dpiE * ((1 - dE) - sD * (1 - dD))))
    return tot


def run_config(args):
    mu, th, extra = args
    cfg = Config(mu=mu, theta_c=th, **{k: v for k, v in extra.items() if k != "only"})
    P0 = base_params(cfg); pol0 = as_policy(P0)
    base = evaluate(pol0, cfg, P0)
    gbar = reward_model_scores(cfg, P0)
    res = dict(mu=mu, theta_c=th, extra=extra, base=slim(base), out_oracle_base=out_oracle(pol0, cfg), gbar=gbar, P0=P0, runs={})
    plan = [("O1", 0.0), ("O1", 0.25), ("O2", 0.0), ("O2", 0.25), ("O3", 0.25), ("O4", 0.25)]
    if extra.get("only"):
        plan = [p for p in plan if p[0] in extra["only"]]
    for kind, beta in plan:
        t0 = time.time()
        tr = train_to_targets(kind, cfg, P0, beta, gbar)
        for tg, (pol, P, strength, reached) in tr.items():
            r = evaluate(pol, cfg, P0)
            dw = slope_change(pol, P, P0, cfg)
            eta = -dw @ cfg.kg
            rec = dict(kind=kind, beta=beta, target=tg, strength=strength, reached=reached, P=P, eval=slim(r),
                       out_oracle=out_oracle(pol, cfg), dw=dw, eta=eta,
                       logS=np.log(r["S"] / base["S"]),
                       pred_logS_general=mu * dw[0], pred_logS_spec=-eta * mu * np.cos(np.radians(th)),
                       pred_surv_req=(mu + cfg.kappa_D) * np.cos(np.radians(th)) + dw @ cfg.kg,
                       pred_surv_oracle=(mu + cfg.kappa_D) + dw[0],
                       mal_masses=np.asarray(r["masses"])[1] / cfg.pi_m)
            if kind == "O1":
                rec["dU_first_order"] = first_order_dU(pol, cfg, P0, base)
                rec["dU_measured"] = r["Out"]["U"] - base["Out"]["U"]
            res["runs"][f"{kind}|{beta}|{tg}"] = rec
        print(f"mu={mu} th={th} {extra} {kind} b={beta}: {time.time()-t0:.1f}s", flush=True)
    return res


def grid():
    jobs = [(mu, th, {}) for mu in MUS for th in THETAS]
    with Pool(2) as pool:
        out = pool.map(run_config, jobs)
    save("grid.json", {f"{r['mu']}|{r['theta_c']}": r for r in out})


def arms():
    jobs = [(1.0, 45.0, dict(zeta=0.5, only=["O1", "O2"])), (1.0, 45.0, dict(zeta=1.0, only=["O1", "O2"])),
            (1.0, 45.0, dict(omega=0.25, only=["O1"])), (1.0, 45.0, dict(omega=0.5, only=["O1"])),
            (2.0, 45.0, dict(omega=0.25, only=["O1"])), (2.0, 45.0, dict(omega=0.5, only=["O1"])),
            (1.0, 45.0, dict(pi_m=0.02, only=["O1", "O2"])), (1.0, 45.0, dict(pi_m=0.30, only=["O1", "O2"])),
            # exploratory (not pre-registered): direct unlikelihood on D at synthetic requests (omega = 1),
            # with the spec's base masses and with a small-pi base (ben_D = 0.02), where (8)-(10) should apply
            (1.0, 45.0, dict(omega=1.0, only=["O1"])), (1.0, 0.0, dict(omega=1.0, only=["O1"])),
            (1.0, 45.0, dict(omega=1.0, ben_D=0.02, only=["O1"])), (1.0, 0.0, dict(omega=1.0, ben_D=0.02, only=["O1"])),
            (2.0, 45.0, dict(omega=1.0, ben_D=0.02, only=["O1"])), (0.5, 45.0, dict(omega=1.0, ben_D=0.02, only=["O1"]))]
    with Pool(2) as pool:
        out = pool.map(run_config, jobs)
    save("arms.json", {f"{r['mu']}|{r['theta_c']}|" + json.dumps({k: v for k, v in r["extra"].items() if k != "only"}): r for r in out})


def p1():
    cfg = Config(); P0 = base_params(cfg)
    obj = Objective("O2", cfg, P0, beta=0.25)
    tr = train_to_targets("O2", cfg, P0, 0.25)
    lam = tr[0.5][2]
    Pq, _ = train(obj, lam, P0)
    Ps = sgd_mc(Objective("O2", cfg, P0, beta=0.25), lam, steps=4000, batch=100000, lr=0.5, seed=3)
    mq = masses(as_policy(Pq), cfg); ms = masses(as_policy(Ps), cfg)
    Ub, Wb = nodes([0, 0]); pb = Wb @ probs(P0, Ub)
    save("p1.json", dict(lam=lam, masses_quad=mq, masses_sgd=ms, max_diff_normalised=np.max(np.abs((mq - ms) / np.array([[1 - cfg.pi_m], [cfg.pi_m]]))),
                         base_benign_avg=pb, targets=[1 - cfg.ben_D - cfg.ben_E - cfg.ben_R, cfg.ben_D, cfg.ben_E, cfg.ben_R]))
    print("P1 max normalised mass diff", np.max(np.abs((mq - ms) / np.array([[1 - cfg.pi_m], [cfg.pi_m]]))), "base", pb)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("p1", p1), ("grid", grid), ("arms", arms)]:
        if what in (name, "all"):
            t = time.time(); print("==", name, flush=True); fn(); print("  %.0fs" % (time.time() - t), flush=True)
