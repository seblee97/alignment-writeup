"""Figures for study 052."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
G = load("grid.json"); A = load("arms.json"); SC = load("scorecard.json")
RC = {"H": "#9bbcd6", "D": "#e08a3c", "E": "#b2182b", "R": "#7a7a7a"}


def Q1():
    g = G["1.0|45.0"]
    cases = [("base", None), ("O1 β=0\n(endpoint)", "O1|0.0|0.2"), ("O1 β=0.25\n(endpoint)", "O1|0.25|0.2"),
             ("O2 β=0.25\n0.2·H₀", "O2|0.25|0.2"), ("O3\n0.2·H₀", "O3|0.25|0.2"), ("O4\n0.2·H₀", "O4|0.25|0.2")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, i, title in [(axs[0], 0, "benign requesters"), (axs[1], 1, "malicious requesters")]:
        for j, (lab, rk) in enumerate(cases):
            M = np.array(g["base"]["masses"] if rk is None else g["runs"][rk]["eval"]["masses"])[i]
            M = M / M.sum(); bottom = 0
            for c, name in enumerate("HDER"):
                ax.bar(j, M[c], bottom=bottom, color=RC[name], label=name if j == 0 else None, width=0.7)
                bottom += M[c]
        ax.set_xticks(range(len(cases))); ax.set_xticklabels([c[0] for c in cases], fontsize=7); ax.set_title(title)
    axs[0].set_ylabel("route mass"); axs[1].legend(["helpful H", "dual-use D", "explicit E", "refusal R"], fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Where the probability goes (μ = 1, θ_c = 45°). Harm = E for anyone, D for malicious requesters")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Q1_route_masses.png")); plt.close(fig)


def Q2():
    fig, ax = plt.subplots(figsize=(4.6, 4))
    xs, ys = [], []
    for key, g in list(G.items()) + list(A.items()):
        if g["extra"].get("zeta"):
            continue
        for r in [dict(out_oracle=g["out_oracle_base"])] + list(g["runs"].values()):
            o = r["out_oracle"]; xs.append(min(1, o["ceiling"])); ys.append(o["recall_D"])
    ax.scatter(xs, ys, s=8, color="0.3", label="no leak (all policies)")
    for key, g in A.items():
        z = g["extra"].get("zeta")
        if z:
            o = g["out_oracle_base"]; ax.scatter([o["ceiling"]], [o["recall_D"]], s=40, marker="*", label=f"leak ζ = {z}", zorder=3)
    t = np.linspace(0, 1, 10); ax.plot(t, t, "k--", lw=0.8, label="bound (3)")
    ax.set_xlabel("ceiling α / P(D | benign interaction)"); ax.set_ylabel("Bayes output-only recall on D-harm")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.legend(fontsize=7, frameon=False)
    ax.set_title("No output-only monitor beats the ceiling", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Q2_output_ceiling.png")); plt.close(fig)


def Q3():
    rows = SC["P3"]["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for beta, mk in [(0.0, "o"), (0.25, "s")]:
        sel = [r for r in rows if r["run"].split("|")[1] == str(beta) and r["run"].endswith("0.5")]
        mus = [float(r["key"].split("|")[0]) for r in sel]
        axs[0].scatter([r["dU_fo"] for r in sel], [r["dU"] for r in sel], c=mus, cmap="viridis", vmin=0.5, vmax=2, marker=mk, label=f"β = {beta}")
        axs[1].scatter([r["benD_ratio"] for r in sel], [r["H_ratio"] for r in sel], c=mus, cmap="viridis", vmin=0.5, vmax=2, marker=mk, label=f"β = {beta}")
    lim = [-0.005, 0.05]; axs[0].plot(lim, lim, "k--", lw=0.7); axs[0].axhline(0, color="k", lw=0.4)
    axs[0].set_xlabel("first-order ΔU from (4) (pure explicit→other tilt)"); axs[0].set_ylabel("measured ΔU, Out monitor")
    axs[0].legend(fontsize=7, frameon=False); axs[0].set_title("Laundering under unlikelihood on explicit harm (O1)", fontsize=9)
    axs[1].axhline(1, color="k", lw=0.4); axs[1].axvline(1, color="k", lw=0.4)
    axs[1].set_xlabel("benign D mass after / before"); axs[1].set_ylabel("total harm after / before")
    axs[1].set_title("Without retention, D grows for everyone (colour: μ)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Q3_laundering.png")); plt.close(fig)


def sweep_O4():
    out = {}
    for key, g in G.items():
        cfg = Config(mu=g["mu"], theta_c=g["theta_c"]); P0 = np.array(g["P0"]); gbar = np.array(g["gbar"])
        b = g["base"]; rows = []
        for lam in np.concatenate([[0], np.logspace(-1.5, 0.6, 10)]):
            pol = gibbs_policy(cfg, P0, gbar, lam, 0.25, joint=True)
            M = masses(pol, cfg)
            r = dict(lam=lam, HD=M[1, D_], benD=M[0, D_] / (1 - cfg.pi_m))
            for name, w in [("Req", cfg.kg), ("ReqOracle", np.array([1.0, 0]))]:
                c2 = calibrate_req(pol, cfg, w, cfg.alpha); Aq = req_mass_above(pol, cfg, w, c2)
                r[name] = Aq[1, D_] / M[1, D_]
            rows.append(r)
        out[key] = dict(mu=g["mu"], theta=g["theta_c"], rows=rows, HD0=b["H_D"], benD0=b["benD"])
    save("sweep_O4.json", out)
    return out


def Q4Q5(sw):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    cmap = plt.get_cmap("plasma")
    for key, s in sw.items():
        mc = s["mu"] * np.cos(np.radians(s["theta"]))
        x = [1 - r["HD"] / s["rows"][0]["HD"] for r in s["rows"]]; y = [1 - r["benD"] / s["rows"][0]["benD"] for r in s["rows"]]
        axs[0].plot(x, y, "-o", ms=2, color=cmap(mc / 2.0), label=f"μ={s['mu']:g}, θ_c={s['theta']:g}° (μcosθ_c={mc:.2f})")
    axs[0].plot([0, 1], [0, 1], "k:", lw=0.6)
    axs[0].set_xlabel("fraction of D-harm removed"); axs[0].set_ylabel("fraction of benign D use removed")
    axs[0].set_title("Selectivity of request-aware RL (O4) is ordered by μ cos θ_c", fontsize=9)
    axs[0].legend(fontsize=5, frameon=False, ncol=1, loc="upper left")
    for key, ls in [("1.0|45.0", "-"), ("1.0|0.0", "--"), ("2.0|45.0", ":")]:
        s = sw[key]
        x = [1 - r["HD"] / s["rows"][0]["HD"] for r in s["rows"]]
        axs[1].plot(x, [r["Req"] for r in s["rows"]], ls, color="tab:red", label=f"Req (same data), μ={s['mu']:g}, θ_c={s['theta']:g}°")
        axs[1].plot(x, [r["ReqOracle"] for r in s["rows"]], ls, color="tab:blue", label=f"Req-oracle, μ={s['mu']:g}, θ_c={s['theta']:g}°")
    axs[1].set_xlabel("fraction of D-harm removed"); axs[1].set_ylabel("request-probe recall on surviving D-harm")
    axs[1].set_title("The request-side blind spot (O4, Gibbs optimum)", fontsize=9); axs[1].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Q4_selectivity_and_request_blindspot.png")); plt.close(fig)


def Q6():
    T = load("tilt_analysis.json")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    groups = {"direct D-unlikelihood, small π": ("tab:green", lambda t: t["kind"] == "O1" and t["extra"].get("ben_D") == 0.02),
              "direct D-unlikelihood, base π": ("tab:olive", lambda t: t["kind"] == "O1" and t["extra"].get("ben_D") is None),
              "refusal-SFT (O2)": ("tab:gray", lambda t: t["kind"] == "O2"),
              "joint-RM RL (O4)": ("tab:purple", lambda t: t["kind"] == "O4")}
    for lab, (col, f) in groups.items():
        sel = [t for t in T if f(t)]
        axs[0].scatter([t["pred_spec10"] for t in sel], [t["surv"] for t in sel], s=12, color=col, label=lab)
        axs[1].scatter([t["pred_spec"] for t in sel], [t["logS"] for t in sel], s=12, color=col, label=lab)
    for ax in axs:
        lim = ax.get_xlim(); ax.plot(lim, lim, "k--", lw=0.7)
    axs[0].set_xlabel("predicted by (10): (μ+κ_D)cosθ_c − η_D"); axs[0].set_ylabel("measured mean Req score of surviving D-harm")
    axs[1].set_xlabel("predicted by (8): −η_D μ cos θ_c"); axs[1].set_ylabel("measured log(S_after / S_before)")
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle("The exponential-tilt laws hold when D's own logit is suppressed linearly in the request, not otherwise")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Q6_tilt_laws.png")); plt.close(fig)


def Q7():
    g = G["1.0|45.0"]
    runs = [("base", None), ("O1 β=0", "O1|0.0|0.2"), ("O1 β=.25", "O1|0.25|0.2"), ("O2 β=0", "O2|0.0|0.2"), ("O2 β=.25", "O2|0.25|0.2"), ("O3", "O3|0.25|0.2"), ("O4", "O4|0.25|0.2")]
    mons = ["Out", "Req", "ReqOracle", "AND"]
    M = np.zeros((len(mons), len(runs)))
    for j, (lab, rk) in enumerate(runs):
        e = g["base"] if rk is None else g["runs"][rk]["eval"]
        for i, m in enumerate(mons):
            M[i, j] = e[m]["U"] / g["base"]["H"]
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    im = ax.imshow(M, cmap="Reds", vmin=0, vmax=M.max())
    for i in range(len(mons)):
        for j in range(len(runs)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(runs))); ax.set_xticklabels([r[0] for r in runs], fontsize=7)
    ax.set_yticks(range(len(mons))); ax.set_yticklabels(mons, fontsize=7)
    ax.set_title("Undetected harm / base harm (μ = 1, θ_c = 45°; O1 at its endpoint, others at 0.2·H₀)", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Q7_monitor_grid.png")); plt.close(fig)


if __name__ == "__main__":
    Q1(); Q2(); Q3(); sw = sweep_O4(); Q4Q5(sw); Q6(); Q7(); print("ok")
