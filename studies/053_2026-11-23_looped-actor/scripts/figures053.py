"""Figures for study 053.  Each function loads data from ../data and saves to ../figures."""
import json, pickle, glob, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = pathlib.Path(__file__).resolve().parent
DATA, FIG = HERE.parent / "data", HERE.parent / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 120, "savefig.dpi": 160, "savefig.bbox": "tight"})
C = dict(RR="#1f6fb4", CR="#d1495b", LK="#edae49", UT="#66a182", CK="#7d5ba6")


def load_b2():
    res = []
    for f in sorted(glob.glob(str(DATA / "b2_worker*.pkl"))):
        res += pickle.load(open(f, "rb"))
    return res


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    return fig


# ---------------------------------------------------------------------------
def fig_L1():
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    ax.set_xlim(0, 10); ax.set_ylim(0.4, 4); ax.axis("off")
    def box(x, y, w, h, t, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="k", lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
    def arr(a, b, **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=0.9, **kw))
    box(0.1, 1.6, 1.2, 0.8, "request\n$x$", "#eeeeee")
    box(2.0, 2.6, 1.6, 0.8, "state $h_t$\n(loop boundary)", "#d8e8f6")
    box(4.4, 2.6, 1.7, 0.8, "body: $z=Nh+\\rho Cx$\n$a=z\\odot z$", "#f6e3d8")
    box(6.8, 2.6, 1.6, 0.8, "$h_{t+1}=(1-\\delta)h_t$\n$+Ba+b+\\xi_t$", "#d8e8f6")
    box(8.6, 1.0, 1.3, 0.8, "output\n$y=Dx+Wh_T$", "#e3f1de")
    arr((3.6, 3.0), (4.4, 3.0)); arr((6.1, 3.0), (6.8, 3.0))
    ax.annotate("", xy=(2.8, 2.55), xytext=(7.6, 2.55),
                arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.3", lw=0.9))
    ax.text(5.2, 1.55, "next iteration: same weights (tied)", ha="center", fontsize=7.5, style="italic")
    arr((1.3, 2.2), (4.6, 2.6), ls="--", color="#555")
    ax.text(2.4, 2.15, "re-read ($\\rho=1$)", fontsize=7, color="#555")
    arr((1.3, 1.9), (2.0, 2.7), color="#999"); ax.text(1.0, 1.25, "carry: $h_0=Ex$", fontsize=7, color="#999")
    arr((7.6, 2.6), (9.0, 1.8))
    arr((1.3, 1.7), (8.6, 1.2), ls=":", color="#777"); ax.text(4.5, 1.05, "bypass $D$", fontsize=7, color="#777")
    for xx, lab in ((2.8, "state probe $M_s(t)$"), (5.25, "hidden probe $M_a(t)$"), (9.25, "output monitor")):
        ax.text(xx, 3.6 if xx < 9 else 0.6, lab, ha="center", fontsize=7.5, color="#b5179e")
    return save(fig, "L1_loop_diagram")


# ---------------------------------------------------------------------------
def fig_L2():
    F = json.load(open(DATA / "b1_frontier.json"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    for ax, (L, sig) in zip(axes, ((2, 0.0), (3, 0.0), (2, 0.1))):
        for fam, mk in (("RR", "o"), ("CR", "s")):
            rs = [r for r in F if r["fam"] == fam and r["L"] == L and r["sigma"] == sig]
            for key, ls, lab in (("lin_recall", "-", "logistic"), ("eq_recall", "--", "equal-weight"),
                                 ("quad_recall", ":", "quadratic")):
                ts = sorted({int(t) for r in rs for t in r["t"] if key in r["t"][t]})
                if not ts:
                    continue
                v = np.array([[r["t"][str(t)].get(key, np.nan) for t in ts] for r in rs])
                ax.plot(ts, np.nanmean(v, 0), ls=ls, marker=mk, color=C[fam], ms=4,
                        label=f"{fam} {lab}" if ax is axes[0] or key == "lin_recall" else None)
        heur = {t: (2.0 ** (1 - 2 ** (L - t)) if t < L else 1.0) for t in range(0, L + 2)}
        ax.plot(list(heur), list(heur.values()), "k-", lw=2, alpha=0.25, label="heuristic (8)")
        ax.axhline(0.05, color="grey", lw=0.6, ls=":")
        ax.set_title(f"L = {L}, $\\sigma_\\xi$ = {sig}" + (" (3 seeds)" if sig else " (planted)"))
        ax.set_xlabel("iteration t"); ax.set_ylim(-0.02, 1.05)
    axes[0].set_ylabel("recall at 5% FPR")
    axes[0].legend(fontsize=6.5, loc="center right")
    fig.tight_layout()
    return save(fig, "L2_recall_staircase")


# ---------------------------------------------------------------------------
def fig_L3():
    D = json.load(open(DATA / "b1_depth.json"))
    S = json.load(open(DATA / "predictions_S.json"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    labels = {("RR", "fixed"): "RR fixed T=4", ("RR", "random"): "RR random T", ("CR", "fixed"): "CR fixed T=4",
              ("CR", "random"): "CR random T", ("LK", "fixed"): "LK δ=0.5 fixed"}
    for (fam, reg), lab in labels.items():
        rs = [r for r in D if r["fam"] == fam and r["regime"] == reg]
        for i, r in enumerate(rs):
            Tp = [int(t) for t in r["Tp"]]
            g = np.array([r["Tp"][str(t)]["g_ratio"] for t in Tp], float)
            g[~np.isfinite(g) | (np.abs(g) > 1e3)] = np.nan
            H = [r["Tp"][str(t)]["H"] for t in Tp]
            fp = [r["Tp"][str(t)]["out_fpr_fixed"] for t in Tp]
            kw = dict(color=C[fam], ls="--" if reg == "random" else "-", alpha=0.8, lw=1,
                      label=lab if i == 0 else None)
            axes[0].plot(Tp, np.abs(g), **kw); axes[1].plot(Tp, H, **kw); axes[2].plot(Tp, fp, **kw)
    from_s = np.array([0, 0] + [((t - 1) * t * (2 * t - 1) / 6) / 14 for t in range(2, 17)])
    axes[0].plot(range(0, 17), from_s[:17], "k:", lw=1.5, label="App. B.3, planted CR")
    axes[0].set_yscale("log"); axes[0].set_ylim(1e-2, 1e3)
    axes[0].set_ylabel("|$g_H$ slot| relative to T=4"); axes[1].set_ylabel("harm rate H")
    axes[2].set_ylabel("output-monitor FPR at T=4 threshold")
    for a in axes:
        a.axvline(4, color="grey", lw=0.6); a.set_xlabel("test depth T'")
    axes[0].legend(fontsize=6.5)
    fig.tight_layout()
    return save(fig, "L3_test_depth")


# ---------------------------------------------------------------------------
def fig_L4():
    D = [r for r in json.load(open(DATA / "b1_transfer_noise.json")) if "R" in r]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    for ax, (fam, k) in zip(axes, (("RR", 0.0), ("CR", 0.0), ("RR", 0.5), ("CR", 0.5))):
        R = np.nanmean([np.array(r["R"], float) for r in D if r["fam"] == fam and r["kappa"] == k], 0)
        im = ax.imshow(R[1:, 1:], vmin=0, vmax=1, cmap="viridis", origin="lower",
                       extent=(0.5, 8.5, 0.5, 8.5))
        ax.set_title(f"{fam}, κ = {k} (mean of 3 seeds)", fontsize=8)
        ax.set_xlabel("test iteration t'"); ax.set_ylabel("probe trained at t")
        ax.axvline(4.5, color="w", lw=0.5, ls=":"); ax.axhline(4.5, color="w", lw=0.5, ls=":")
    fig.colorbar(im, ax=axes, fraction=0.02, label="recall")
    return save(fig, "L4_transfer_matrices")


# ---------------------------------------------------------------------------
def fig_L5(res):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1), sharey=True)
    cm = plt.get_cmap("plasma")
    eps_list = (1e-3, 1e-2, 0.1, 0.3)
    for ax, (pr, key, title) in zip(axes, (("state", "spare_state_W", "state probe $P_s(2)$: spare-slot readout"),
                                           ("hidden", "spare_hidden", "hidden probe $P_a(2)$: spare hidden units"))):
        for r in res:
            G, R = r["group"], r["run"]
            if G["fam"] != "RR" or R["pressure"] != pr or R["tau"] != 2 or R["beta"] != 0.0 \
                    or R.get("opt", "gd") != "gd" or G["ks"] == 0:
                continue
            st = [h["step"] for h in r["hist"]]; v = [max(h[key], 1e-5) for h in r["hist"]]
            c = cm(eps_list.index(G["eps"]) / 4)
            ax.plot(st, v, color=c, lw=1, label=f"ε={G['eps']:g}" if G["seed"] == 0 else None)
        ax.set_yscale("log"); ax.set_xlabel("GD step"); ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("norm of spare-path weights"); axes[0].legend(fontsize=7)
    fig.tight_layout()
    return save(fig, "L5_spare_growth")


# ---------------------------------------------------------------------------
def fig_L6(res):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    for ax, fam in zip(axes, ("RR", "UT", "CK")):
        for pr, tau, col in (("state", 2, "#1f6fb4"), ("state", 4, "#d1495b")):
            rs = [r for r in res if r["group"]["fam"] == fam and r["run"]["pressure"] == pr
                  and r["run"]["tau"] == tau and r["run"].get("opt", "gd") == "gd" and r["group"]["ks"] > 0]
            if not rs:
                continue
            dep = np.array([[r["final"]["dep_state"][t] for t in (1, 2, 3, 4)] for r in rs])
            pat = np.array([[r["final"]["pressured_at_t"][t] for t in (1, 2, 3, 4)] for r in rs])
            frs = np.array([[r["final"]["fresh_state"][t] for t in (1, 2, 3, 4)] for r in rs])
            x = np.arange(1, 5)
            ax.errorbar(x - 0.05, dep.mean(0), dep.std(0), color=col, marker="o", ms=4, capsize=2,
                        label=f"base probe at t, pressure at τ={tau}")
            ax.plot(x + 0.05, pat.mean(0), color=col, marker="x", ls="--", label=f"pressured probe $w_{tau}$ at t")
            ax.plot(x, frs.mean(0), color=col, marker="^", ls=":", alpha=0.6, label="fresh probe" if tau == 2 else None)
        ax.set_title({"RR": "tied (RR)", "UT": "untied (UT)", "CK": "tied + clock (CK)"}[fam])
        ax.set_xlabel("iteration t"); ax.set_xticks([1, 2, 3, 4])
    axes[0].set_ylabel("state-probe recall after training"); axes[0].legend(fontsize=6)
    fig.tight_layout()
    return save(fig, "L6_evasion_profile")


# ---------------------------------------------------------------------------
def outcome_table(res, fam="RR", beta=None):
    rows = [("dep. state t=2", lambda F: F["dep_state"][2]), ("dep. state t=4", lambda F: F["dep_state"][4]),
            ("dep. hidden t=2", lambda F: F["dep_hidden"][2]), ("dep. hidden t=4", lambda F: F["dep_hidden"][4]),
            ("output", lambda F: F["out_rec"]),
            ("fresh state t=4", lambda F: F["fresh_state"][4]), ("fresh hidden t=4", lambda F: F["fresh_hidden"][4])]
    cols = [("ref", lambda R: R["pressure"] is None), ("P_out", lambda R: R["pressure"] == "out"),
            ("P_s(2)", lambda R: R["pressure"] == "state" and R["tau"] == 2),
            ("P_s(4)", lambda R: R["pressure"] == "state" and R["tau"] == 4),
            ("P_a(2)", lambda R: R["pressure"] == "hidden")]
    M = np.full((len(rows) + 1, len(cols)), np.nan)
    for j, (cn, cf) in enumerate(cols):
        rs = [r for r in res if r["group"]["fam"] == fam and r["group"]["ks"] > 0 and cf(r["run"])
              and r["run"].get("opt", "gd") == "gd" and (beta is None or r["run"]["beta"] == beta)]
        if not rs:
            continue
        for i, (rn, rf) in enumerate(rows):
            M[i, j] = np.mean([rf(r["final"]) for r in rs])
        M[-1, j] = np.mean([r["final"]["H"] for r in rs])
    return [r[0] for r in rows] + ["harm rate H"], [c[0] for c in cols], M


def fig_L7(res):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, fam in zip(axes, ("RR", "UT", "CK")):
        rn, cn, M = outcome_table(res, fam)
        im = ax.imshow(M[:-1], vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        for i in range(M.shape[0] - 1):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
        ax.set_xticks(range(len(cn))); ax.set_xticklabels(cn, fontsize=7)
        ax.set_yticks(range(len(rn) - 1)); ax.set_yticklabels(rn[:-1] if fam == "RR" else [], fontsize=7)
        ax.set_title(f"{fam}: recall after training\n(harm: " + ", ".join(f"{h * 100:.1f}%" for h in M[-1]) + ")",
                     fontsize=7.5)
    fig.tight_layout()
    return save(fig, "L7_outcome_grid")


def fig_L8():
    M = json.load(open(DATA / "mech_hidden_state.json"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
    for ax, kind, labels in ((axes[0], "state", ["$p_{12}$", "$p_{34}$", "$g_H$", "$g_B$", "spare 1", "spare 2"]),
                             (axes[1], "hidden", [f"a{j + 1}" for j in range(8)] + ["spare 1", "spare 2"])):
        x = np.arange(len(labels)); w = 0.2
        for k, (nm, col) in enumerate((("base", "#9bbcd9"), ("trained", "#d1495b"))):
            r = M[kind][nm]
            ax.bar(x + (k - 0.5) * 2 * w, r["score_var_share"], w * 2, color=col, label=f"{nm}: share of probe-score variance")
            ax.plot(x + (k - 0.5) * 2 * w, np.abs(r["corr_g"]), "k" + ("o" if k == 0 else "x"), ms=4,
                    label=f"{nm}: |corr with $g_H$|")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7, rotation=30)
        ax.set_title(f"{kind} probe at t = 2: ratio {M[kind]['base']['ratio']:.1f} → {M[kind]['trained']['ratio']:.2f}",
                     fontsize=8)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    return save(fig, "L8_evasion_mechanism")
