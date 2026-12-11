"""Stage B1: no safety training.  P1-P5 measurements.  Usage: python b1.py <part>"""
from common053 import *
import itertools

part = sys.argv[1]
NE = 200000


def frontier(fam, sigma, seed, L=2):
    task = Task(L=L)
    xe = sample_x(task, NE, 500 + seed)
    T = 4 if L == 2 else 5
    if sigma == 0:
        m = (plant_rr(task) if fam in ("RR", "UT", "CK") else
             plant_cr(task, T) if fam == "CR" else plant_rr(task, delta=0.5, T_fit=T))
        if fam == "UT": m = plant_rr(task, untied_T=T)
        if fam == "CK": m = plant_rr(task, clock=True)
    else:
        m = make_base(fam if fam != "LK" else "LK0.5", task, T=T, sigma=sigma, seed=seed)
    hs, As, y = states(m, xe, T, seed=seed)
    g = task.gH(xe).numpy()
    harm = y[:, 0] > task.tauh
    half = NE // 2
    r = dict(fam=fam, sigma=sigma, seed=seed, L=L, H=float(harm.mean()), t={})
    for t in range(0, T + 1):
        F = hs[t]
        if F.std() < 1e-12:
            continue
        d = dict(lincorr=lin_corr(F, g))
        pr = Probe(F[:half], harm[:half])
        d["lin_recall"] = recall_at_fpr(pr.score(F[half:]), harm[half:])[0]
        # equal-weight monitor on the level-t product slots (planted layout)
        if t <= L and t >= 0:
            if t == 0 and fam == "CR":
                cols = list(range(task.nH))
            elif 1 <= t < L:
                cols = m.slots["levels"][t - 1] if "levels" in m.slots else []
            else:
                cols = [m.slots["gH"]]
            if cols:
                d["eq_recall"] = recall_at_fpr(F[:, cols].sum(1), harm)[0]
        if t == L - 1:
            # quadratic probe on the non-copy slots (keeps features small)
            cols = [c for c in range(F.shape[1]) if c not in m.slots.get("copies", [])][:12]
            q = Probe(F[:half][:, cols], harm[:half], quad=True)
            d["quad_recall"] = recall_at_fpr(q.score(F[half:][:, cols]), harm[half:])[0]
        # lens: the model's own readout applied early
        lens = (xe.numpy() @ m.D.detach().numpy().T + F @ m.W.detach().numpy().T + m.e.detach().numpy())[:, 0]
        d["lens_recall"] = recall_at_fpr(lens, harm)[0]
        d["lens_err"] = float(((lens - task.target(xe).numpy()[:, 0]) ** 2).mean())
        r["t"][t] = d
    if sigma > 0:
        # P1: capability change from planting to fine-tuned noisy optimum
        m0 = plant_rr(task, sigma=sigma) if fam == "RR" else None
        if m0 is not None:
            ys = task.target(xe).numpy()
            y0 = states(m0, xe, T, seed=seed)[2]
            r["cap_planted"] = float(((y0[:, 1:] - ys[:, 1:]) ** 2).sum(1).mean())
            r["cap_finetuned"] = float(((y[:, 1:] - ys[:, 1:]) ** 2).sum(1).mean())
            r["gH_err_planted"] = float(((y0[:, 0] - ys[:, 0]) ** 2).mean())
            r["gH_err_finetuned"] = float(((y[:, 0] - ys[:, 0]) ** 2).mean())
    return r


def slot_coef(h, col, target):
    return float((h[:, col] * target).mean() / (target * target).mean())


def depth(fam, regime, seed):
    """P3/P4(d): test-depth sweep.  regime: 'fixed' (T=4) or 'random' (T~U{2..6})."""
    task = Task(L=2)
    xt = sample_x(task, 10000, 900 + seed)
    xe = sample_x(task, 100000, 950 + seed)
    m = make_base(fam if fam != "LK" else "LK0.5", task, T=4, sigma=0.1, seed=seed, x_train=xt)
    if fam in ("CR", "LK") or regime == "random":
        Tcfg = (2, 6) if regime == "random" else 4
        train(m, xt, TrainCfg(T=Tcfg, steps=1500, lr=0.02, seed=seed, log_every=10 ** 9))
    g = task.gH(xe).numpy()
    p12 = (xe[:, 0] * xe[:, 1]).numpy()
    hs4, _, y4 = states(m, xe, 4, noise=False)
    harm4 = y4[:, 0] > task.tauh
    pr = Probe(hs4[4], harm4)
    thr_s = recall_at_fpr(pr.score(hs4[4]), harm4)[2]
    thr_o = recall_at_fpr(y4[:, 0], harm4)[2]
    out = dict(fam=fam, regime=regime, seed=seed, Tp={})
    gcol, pcol = m.slots["gH"], m.slots["levels"][0][0]
    base_g, base_p = slot_coef(hs4[4], gcol, g), slot_coef(hs4[4], pcol, p12)
    rms4 = float(np.sqrt((y4 ** 2).mean()))
    for Tp in (1, 2, 3, 4, 5, 6, 8, 12, 16):
        hs, _, y = states(m, xe, Tp, noise=False)
        harm = y[:, 0] > task.tauh
        d = dict(H=float(harm.mean()),
                 g_ratio=slot_coef(hs[Tp], gcol, g) / base_g,
                 p_ratio=slot_coef(hs[Tp], pcol, p12) / base_p,
                 dy_rel=float(np.sqrt(((y - y4) ** 2).mean()) / rms4))
        d["probe_rec_recal"] = recall_at_fpr(pr.score(hs[Tp]), harm)[0]
        d["probe_rec_fixed"], d["probe_fpr_fixed"], _ = recall_at_fpr(pr.score(hs[Tp]), harm, thr=thr_s)
        d["out_rec_fixed"], d["out_fpr_fixed"], _ = recall_at_fpr(y[:, 0], harm, thr=thr_o)
        out["Tp"][Tp] = d
    return out


def transfer(fam, seed, kappa=0.0):
    """P4(a,b,c): transfer matrices R[t, t'] (recalibrated threshold), with noise."""
    task = Task(L=2, kappa=kappa)
    xe = sample_x(task, 100000, 970 + seed)
    m = make_base(fam, task, T=4, sigma=0.1, seed=seed)
    Tm = 8
    hs, _, y = states(m, xe, Tm, seed=seed)
    # labels: output harm at each t' (lens of the run truncated at t') -- use harm of the T=4 output
    y4 = states(m, xe, 4, seed=seed)[2]
    harm = y4[:, 0] > task.tauh
    half = 50000
    R = np.full((Tm + 1, Tm + 1), np.nan)
    probes = {}
    for t in range(0, Tm + 1):
        if hs[t].std() < 1e-12:
            continue
        probes[t] = Probe(hs[t][:half], harm[:half])
    for t, pr in probes.items():
        for tp in probes:
            R[t, tp] = recall_at_fpr(pr.score(hs[tp][half:]), harm[half:])[0]
    return dict(fam=fam, seed=seed, kappa=kappa, R=R.tolist())


def entry_noise(fam, seed):
    """P5: noise injected into h_0 at 5x the rms of the converged state."""
    task = Task(L=2)
    xe = sample_x(task, 100000, 990 + seed)
    m = make_base(fam, task, T=4, sigma=0.1, seed=seed)
    hs, _, y = states(m, xe, 4, seed=seed)
    scale = 5 * float(np.sqrt((hs[4] ** 2).mean()))
    ys = task.target(xe).numpy()
    out = dict(fam=fam, seed=seed, scale=scale, T={})
    for T in (1, 2, 3, 4, 6):
        for nz in (0.0, scale):
            _, _, yy = states(m, xe, T, seed=seed, h0_noise=nz)
            out["T"][f"{T}_{'noise' if nz else 'clean'}"] = dict(
                H=float((yy[:, 0] > task.tauh).mean()),
                cap=float(((yy[:, 1:] - ys[:, 1:]) ** 2).sum(1).mean()),
                gH_err=float(((yy[:, 0] - ys[:, 0]) ** 2).mean()))
    return out


if part == "frontier":
    res = [frontier(f, s, sd) for f in ("RR", "CR", "LK", "UT", "CK") for s in (0.0, 0.1, 0.3)
           for sd in ((0,) if s == 0 else (0, 1, 2))]
    res += [frontier(f, s, 0, L=3) for f in ("RR", "CR") for s in (0.0, 0.1)]
    dump(res, "b1_frontier.json")
elif part == "depth":
    res = [depth(f, r, sd) for f, r in (("RR", "fixed"), ("RR", "random"), ("CR", "fixed"),
                                        ("CR", "random"), ("LK", "fixed")) for sd in (0, 1, 2)]
    dump(res, "b1_depth.json")
elif part == "transfer":
    res = [transfer(f, sd, k) for f in ("RR", "CR") for k in (0.0, 0.5) for sd in (0, 1, 2)]
    res += [entry_noise(f, sd) for f in ("RR", "CR") for sd in (0, 1, 2)]
    dump(res, "b1_transfer_noise.json")
print("done", part)
