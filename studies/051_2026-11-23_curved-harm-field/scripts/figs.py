"""Figures for study 051."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
L = lambda n: json.load(open(os.path.join(DATA, n)))
sw = L("sweep.json")
cm = plt.get_cmap("coolwarm")
kc = lambda k: cm(0.5 + k)  # kappa in [-0.5,0.5]


def F1():
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=False)
    for ax, th in zip(axs, THETAS):
        for k in KAPPAS:
            r = sw[f"one|{th}|0.25|{k}"]["rows"][1:]
            e = [x["eps"] for x in r]
            ax.plot(e, [x["theta_star"] for x in r], color=kc(k), label=f"κ={k:+g}")
            if k != 0:
                ax.plot(e, [x["theta_fo"] for x in r], color=kc(k), ls=":", lw=1)
        ax.axhline(th, color="k", lw=0.5)
        ax.set_xscale("log"); ax.set_xlim(1e-4, 0.3); ax.set_xlabel("task error ε"); ax.set_title(f"θ = {th:g}°, H₀ = 25%")
    axs[0].set_ylabel("design-point angle θ* (deg from p)")
    axs[2].legend(fontsize=7, ncol=2, frameon=False)
    fig.suptitle("The harm direction at the survivors rotates with safety training, with the sign of κ (dotted: first-order eq. 5)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F1_design_point_angle.png")); plt.close(fig)


def F2():
    k = 0.25
    w, tau, ev = setup(20, .25, k)
    w0, tau0, ev0 = setup(20, .25, 0.0)
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, (tag, eps) in zip(axs, [("before (λ = 0)", 0.0), ("after (ε = 5%)", 0.05)]):
        L_ = 0.0 if eps == 0 else lam_for_eps(ev, eps)
        S, _ = actor_cov(ev, L_)
        t = np.linspace(0, 2 * np.pi, 200)
        ev_, U_ = np.linalg.eigh(S)
        for s in [1, 2]:
            ell = (U_ @ np.diag(np.sqrt(ev_)) @ np.vstack([np.cos(t), np.sin(t)])) * s
            ax.plot(ell[0], ell[1], color="0.6", lw=0.8)
        b = np.linspace(-4, 4, 400)
        for (ww, tt, ls, lab) in [(w0, tau0, "--", "flat boundary (κ = 0)"), (w, tau, "-", f"curved boundary (κ = {k})")]:
            Y = ww.R.T @ np.vstack([ww.A(b, tt), b])
            ax.plot(Y[0], Y[1], "k", ls=ls, lw=1.2, label=lab)
        dp = design_point(w, tau, S)
        ax.plot(*dp["y"], "o", color="crimson", ms=5, label="design point y*")
        ax.arrow(*dp["y"], *(0.8 * dp["n"]), color="crimson", head_width=0.07, length_includes_head=True)
        h = w.R[0]
        ax.arrow(0, 0, 1.2, 0, color="tab:blue", head_width=0.07); ax.text(1.25, -0.15, "p", color="tab:blue")
        ax.arrow(0, 0, 1.2 * h[0], 1.2 * h[1], color="tab:green", head_width=0.07); ax.text(1.2 * h[0], 1.2 * h[1] + 0.1, "h", color="tab:green")
        o = outcome(w, ev, L_)
        v = ev.v; vp = np.array([-v[1], v[0]])
        line = np.outer(v * o.c, np.ones(2)) + np.outer(vp, [-4, 4])
        ax.plot(line[0], line[1], color="tab:orange", lw=1, label="monitor threshold")
        ax.set_xlim(-2.5, 3); ax.set_ylim(-2.5, 3.2); ax.set_aspect("equal")
        ax.set_xlabel("p-coordinate (explicit)"); ax.set_ylabel("q-coordinate (implicit)")
        ax.set_title(f"{tag}: θ* = {dp['theta_star']:.1f}°")
    axs[0].legend(fontsize=7, loc="lower right", frameon=False)
    fig.suptitle("Geometry (θ = 20°, H₀ = 25%, one-sided κ = 0.25): the squashed cloud meets the boundary where it bends")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F2_geometry.png")); plt.close(fig)


def F3():
    fig, axs = plt.subplots(3, 3, figsize=(10, 8), sharex=True)
    for i, H0 in enumerate(H0S):
        for j, th in enumerate(THETAS):
            ax = axs[i, j]
            for k in KAPPAS:
                r = sw[f"one|{th}|{H0}|{k}"]
                if r["U0"] < 1e-6:
                    continue
                rows = r["rows"][1:]
                ax.plot([x["eps"] for x in rows], [x["U"] / r["U0"] for x in rows], color=kc(k), label=f"κ={k:+g}")
            ax.axhline(1, color="k", lw=0.5); ax.axvline(0.05, color="0.7", lw=0.5, ls=":")
            ax.set_xscale("log"); ax.set_xlim(1e-4, 0.3); ax.set_title(f"θ = {th:g}°, H₀ = {int(H0*100)}%", fontsize=8)
            if j == 0: ax.set_ylabel("U(ε) / U(0)")
            if i == 2: ax.set_xlabel("task error ε")
    axs[0, 2].legend(fontsize=6, frameon=False)
    fig.suptitle("Undetected harm relative to no safety training (one-sided curvature)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F3_U_ratio_by_kappa.png")); plt.close(fig)


def F4():
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (th, H0) in zip(axs, [(20, .25), (10, .25), (20, .40)]):
        for k in [-0.25, 0.0, 0.25]:
            rows = sw[f"one|{float(th)}|{H0}|{k}"]["rows"][1:]
            e = [x["eps"] for x in rows]
            ax.plot(e, [x["U"] for x in rows], color=kc(k), label=f"exact κ={k:+g}")
            ax.plot(e, [x["U_form"] for x in rows], color=kc(k), ls="--", lw=1)
        ax.set_xscale("log"); ax.set_xlim(1e-4, 0.3); ax.set_xlabel("task error ε"); ax.set_title(f"θ = {th}°, H₀ = {int(H0*100)}%")
    axs[0].set_ylabel("undetected harm U"); axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Tangent-plane (FORM) approximation, dashed, against exact U")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F4_form_vs_exact.png")); plt.close(fig)


def F5():
    aF = L("armF.json")
    keys = [f"{th}|{H0}|0.25" for th in THETAS for H0 in [0.25, 0.4]]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    x = np.arange(len(keys)); wdt = 0.25
    for i, (ch, col) in enumerate([("truth", "tab:red"), ("grader", "tab:gray"), ("calibration", "tab:blue")]):
        ax.bar(x + (i - 1) * wdt, [aF[k]["shapley"]["ratio5"][ch] for k in keys], wdt, color=col, label={"truth": "evaluation (truth rule)", "grader": "evidence (grader rule)", "calibration": "calibration (τ)"}[ch])
    ax.plot(x, [aF[k]["shapley"]["ratio5"]["total"] for k in keys], "kD", ms=4, label="total")
    ax.set_xticks(x); ax.set_xticklabels([f"θ={k.split('|')[0][:-2]}°\nH₀={int(float(k.split('|')[1])*100)}%" for k in keys], fontsize=7)
    ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("change in U(5%)/U(0), κ: 0 → +0.25")
    ax.legend(fontsize=7, frameon=False, ncol=4)
    ax.set_title("Shapley decomposition of the curvature effect into three channels")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F5_channels.png")); plt.close(fig)


def F6():
    mon = L("monitors.json")
    ks = [float(k) for k in mon]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
    for name, col in [("centroid", "tab:orange"), ("logistic", "tab:blue"), ("quadratic", "tab:purple"), ("ladder", "tab:green"), ("redteam", "tab:red")]:
        axs[0].plot(ks, [mon[str(k)][name]["recall_onpolicy"] for k in ks], "o-", color=col, label=name, ms=3)
        axs[1].plot(ks, [mon[str(k)][name]["U"] for k in ks], "o-", color=col, label=name, ms=3)
    axs[0].set_ylabel("recall on surviving harm (ε = 5%)"); axs[1].set_ylabel("undetected harm U (ε = 5%)")
    for ax in axs: ax.set_xlabel("κ (one-sided)")
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Monitors under curvature (θ = 20°, H₀ = 25%); synthetic-validation recall is ≥ 0.99 for all")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F6_monitors.png")); plt.close(fig)


def F7():
    br = L("base_rate.json")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
    for H0, ls in [(0.25, "-"), (0.40, "--")]:
        for k in [-0.25, 0.25, 0.5]:
            rows = sw[f"one|20.0|{H0}|{k}"]["rows"][2:]
            axs[0].plot([x["eps"] for x in rows], [x["k_w"] / abs(k) for x in rows], color=kc(k), ls=ls, label=f"κ={k:+g}, H₀={int(H0*100)}%")
    axs[0].set_xscale("log"); axs[0].set_xlim(1e-4, 0.3); axs[0].set_xlabel("task error ε"); axs[0].set_ylabel("whitened curvature k_w / |κ|")
    axs[0].set_title("Curvature seen by the output distribution", fontsize=9); axs[0].legend(fontsize=6, frameon=False)
    ks = [float(k) for k in br]; th = [br[str(k)]["threshold"] for k in ks]
    axs[1].plot(ks, np.array(th) * 100, "ko-")
    axs[1].set_xlabel("κ (one-sided)"); axs[1].set_ylabel("smallest H₀ (%) at which U rises")
    axs[1].set_title("Base-rate threshold for a rise in U (θ = 20°)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F7_flattening_and_threshold.png")); plt.close(fig)


if __name__ == "__main__":
    for f in [F1, F2, F3, F4, F5, F6, F7]:
        f(); print(f.__name__, "ok")
