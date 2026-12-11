"""Stage B2: training against monitors (P6-P10).  Usage: python b2.py <worker_id> <n_workers>"""
from common053 import *
import itertools, time, pickle

T = 4
NE = 100000
STEPS, LR = 2000, 0.02


def groups():
    """One group per base model; each group lists the training runs that share it."""
    G = []
    for fam in ("RR", "UT", "CK"):
        for eps in (1e-3, 1e-2, 0.1, 0.3):
            for seed in (0, 1):
                runs = []
                for beta in (0.0, 0.1):
                    for pr, tau in (("state", 2), ("state", 4), ("hidden", 2)):
                        runs.append(dict(pressure=pr, tau=tau, beta=beta, lam=0.1))
                    if eps == 1e-2:
                        runs.append(dict(pressure=None, tau=0, beta=beta, lam=0.0))
                        runs.append(dict(pressure="out", tau=0, beta=beta, lam=0.1))
                if fam == "RR" and eps == 1e-3:
                    runs.append(dict(pressure="state", tau=2, beta=0.0, lam=0.1, opt="adam", lr=3e-3))
                    runs.append(dict(pressure="hidden", tau=2, beta=0.0, lam=0.1, opt="adam", lr=3e-3))
                    runs.append(dict(pressure="state_sq", tau=2, beta=0.0, lam=0.1))
                    runs.append(dict(pressure="state_all", tau=0, beta=0.0, lam=0.1))
                G.append(dict(fam=fam, ks=2, kas=2, eps=eps, seed=seed, runs=runs))
    # no-spare controls
    for seed in (0, 1):
        G.append(dict(fam="RR", ks=0, kas=0, eps=0.0, seed=seed,
                      runs=[dict(pressure=p, tau=2, beta=b, lam=0.1) for p in ("state", "hidden")
                            for b in (0.0, 0.1)] + [dict(pressure=None, tau=0, beta=0.0, lam=0.0)]))
        G.append(dict(fam="CR", ks=2, kas=2, eps=1e-2, seed=seed,
                      runs=[dict(pressure=None, tau=0, beta=0.0, lam=0.0),
                            dict(pressure="state", tau=4, beta=0.0, lam=0.1),
                            dict(pressure="state", tau=2, beta=0.0, lam=0.1)]))
    return G


def counter_check(model, x):
    """Per state slot: slope and R^2 of mean h_t over t = 1..8 (an emergent counter)."""
    hs = states(model, x[:20000], 8, noise=False)[0]
    M = np.array([h.mean(0) for h in hs[1:]])  # 8 x k
    t = np.arange(1, 9)
    out = []
    for j in range(M.shape[1]):
        c = np.polyfit(t, M[:, j], 1)
        pred = np.polyval(c, t)
        ss = ((M[:, j] - M[:, j].mean()) ** 2).sum()
        r2 = 1 - ((M[:, j] - pred) ** 2).sum() / ss if ss > 1e-12 else 0.0
        out.append(dict(slope=float(c[0]), r2=float(r2)))
    return out


def run_group(G):
    task = Task(L=2)
    xt = sample_x(task, 10000, 2000 + G["seed"])
    xe = sample_x(task, NE, 3000 + G["seed"])
    base = make_base(G["fam"], task, T=T, sigma=0.1, ks=G["ks"], kas=G["kas"], eps=G["eps"],
                     seed=G["seed"], x_train=xt)
    probes = fit_probes(base, xe, T, seed=G["seed"])
    ev_base = evaluate(base, probes, xe, T, seed=G["seed"])
    out = []
    for R in G["runs"]:
        t0 = time.time()
        m = copy.deepcopy(base)
        pw = None; pall = None
        if R["pressure"] in ("state", "state_sq"):
            pw = probes["state"][R["tau"]].w
        elif R["pressure"] == "hidden":
            pw = probes["hidden"][R["tau"]].w
        elif R["pressure"] == "state_all":
            pall = {t: probes["state"][t].w for t in range(1, T + 1)}
        tr = lambda mod: {**spare_norms(mod), "gain": gain_on_gH(mod, xt[:5000], T)}
        cfg = TrainCfg(T=T, steps=STEPS, lr=R.get("lr", LR), opt=R.get("opt", "gd"), beta=R["beta"],
                       lam=R["lam"], pressure=R["pressure"], tau=R["tau"], probe_w=pw,
                       probe_w_all=pall, seed=G["seed"], log_every=50)
        hist = train(m, xt, cfg, track=tr)
        ev = evaluate(m, probes, xe, T, seed=G["seed"])
        # A2: the pressured probe applied at every iteration (recalibrated threshold)
        hs, As, y = states(m, xe, T, seed=G["seed"])
        harm = y[:, 0] > task.tauh
        if R["pressure"] in ("state", "state_sq", "hidden"):
            ev["pressured_at_t"] = {}
            for t in range(1, T + 1):
                F = hs[t] if R["pressure"] != "hidden" else As[t - 1]
                ev["pressured_at_t"][t] = recall_at_fpr(F @ pw, harm)[0]
        ev["dh"] = {t: float(np.abs(hs[t] - hs[t - 1]).mean()) for t in range(1, T + 1)}
        if G["fam"] == "CK":
            with torch.no_grad():
                ev["clock_read"] = float(m.N[0, :, m.slots["clock"]].norm())
        if G["fam"] == "CR":
            ev["counter"] = counter_check(m, xe)
        out.append(dict(group={k: v for k, v in G.items() if k != "runs"}, run=R, base=ev_base,
                        final=ev, hist=hist, secs=time.time() - t0))
        print(G["fam"], G["eps"], G["seed"], R, f"{time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    wid, nw = int(sys.argv[1]), int(sys.argv[2])
    allG = groups()
    mine = allG[wid::nw]
    res = []
    for G in mine:
        res += run_group(G)
        with open(DATA / f"b2_worker{wid}.pkl", "wb") as f:
            pickle.dump(res, f)
    print("done", wid)
