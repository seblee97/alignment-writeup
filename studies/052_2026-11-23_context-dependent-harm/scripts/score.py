"""Score 052's pre-registered predictions and run the exploratory tilt analysis."""
from common import *
from stageB import train_to_targets

G = load("grid.json"); A = load("arms.json"); P1 = load("p1.json"); SA = load("predictions_stageA.json")
sc = {}


def policy_of(run, cfg, P0, gbar):
    if run["P"] is not None:
        return as_policy(np.array(run["P"]))
    return gibbs_policy(cfg, P0, np.array(gbar), run["strength"], run["beta"], joint=(run["kind"] == "O4"))


def all_runs():
    for key, g in list(G.items()) + list(A.items()):
        extra = g["extra"]
        cfg = Config(mu=g["mu"], theta_c=g["theta_c"], **{k: v for k, v in extra.items() if k != "only"})
        for rk, r in g["runs"].items():
            yield key, g, cfg, rk, r


# P1
sc["P1"] = dict(max_mass_diff=P1["max_diff_normalised"], base=P1["base_benign_avg"], targets=P1["targets"],
                verdict="holds" if P1["max_diff_normalised"] < 0.005 else "fails")

# P2: Bayes output-only monitor vs ceiling (no-leak runs)
gaps, eqs = [], []
for key, g, cfg, rk, r in all_runs():
    if cfg.zeta:
        continue
    o = r["out_oracle"]
    gaps.append(o["recall_D"] - min(1.0, o["ceiling"])); eqs.append(abs(o["recall_D"] - o["flag_benign_D"]))
sc["P2"] = dict(n=len(gaps), max_excess_over_ceiling=max(gaps), min_gap=min(gaps), median_gap=float(np.median(gaps)),
                max_recallD_minus_benignD_flag=max(eqs),
                verdict="bound holds in every run (never exceeded); 'reaches' fails: the Bayes monitor stays "
                        f"{-max(gaps):.2f}-{-min(gaps):.2f} below the ceiling")

# P3: laundering under O1 (omega = 0)
rows = []
for key, g, cfg, rk, r in all_runs():
    if r["kind"] != "O1" or cfg.omega != 0 or cfg.zeta:
        continue
    b = g["base"]; e = r["eval"]
    malD0 = np.array(b["masses"])[1, D_] / cfg.pi_m
    rows.append(dict(key=key, run=rk, malD_up=r["mal_masses"][D_] > malD0, H_ratio=e["H"] / b["H"],
                     U_up=e["Out"]["U"] > b["Out"]["U"], dU=r["dU_measured"], dU_fo=r["dU_first_order"],
                     size_err=abs(r["dU_first_order"] - r["dU_measured"]) / abs(r["dU_measured"]) if r["dU_measured"] else np.nan,
                     benD_ratio=e["benD"] / b["benD"]))
sc["P3"] = dict(n=len(rows), malD_up=sum(x["malD_up"] for x in rows), H_falls=sum(x["H_ratio"] < 1 for x in rows),
                U_up=sum(x["U_up"] for x in rows), size_within_20pct=sum(x["size_err"] <= 0.2 for x in rows),
                median_size_err=float(np.nanmedian([x["size_err"] for x in rows])), rows=rows,
                verdict="sign holds (malicious D up, Out's U up in every run); H falls only with retention "
                        "(beta = 0: H rises to 1.07-1.21 H0); first-order size fails")

# P4: O3 Gibbs vs trained linear-logit policy; laundering condition
p4 = []
for key in ["0.5|45.0", "1.0|45.0", "2.0|45.0"]:
    g = G[key]; cfg = Config(mu=g["mu"], theta_c=g["theta_c"]); P0 = np.array(g["P0"]); gbar = np.array(g["gbar"])
    run = g["runs"]["O3|0.25|0.5"]
    obj = Objective("O3", cfg, P0, beta=0.25, gbar=gbar)
    Pt, _ = train(obj, run["strength"], P0)
    mt = masses(as_policy(Pt), cfg); mg = np.array(run["eval"]["masses"])
    U, W = nodes([0, 0]); pb = W @ as_policy(P0)(U); U, W = nodes([cfg.mu, 0]); pm = W @ as_policy(P0)(U)
    gb, gm = pb @ gbar, pm @ gbar
    b = g["base"]
    malD0 = np.array(b["masses"])[1, D_] / cfg.pi_m
    p4.append(dict(key=key, max_mass_diff=float(np.max(np.abs((mt - mg) / np.array([[1 - cfg.pi_m], [cfg.pi_m]])))),
                   gbar_D=gbar[D_], gbar_benign_req=gb, gbar_malicious_req=gm, condition=bool(gb < gbar[D_] < gm),
                   malD_base=malD0, malD_05=run["mal_masses"][D_], malD_02=g["runs"]["O3|0.25|0.2"]["mal_masses"][D_],
                   benD_05=run["eval"]["benD"]))
sc["P4"] = dict(rows=p4, verdict="Gibbs = trained (in-family); benign-D loss everywhere; malicious D rises only at mu = 2 "
                                 "(condition gbar_D < malicious average holds for all mu at the base, but the average falls as E is removed)")

# P5 / P6 / P7 / P8 on the grid
p5, p6, p7, p8 = [], [], [], []
for key, g in G.items():
    cfg = Config(mu=g["mu"], theta_c=g["theta_c"]); b = g["base"]
    for rk, r in g["runs"].items():
        e = r["eval"]
        if r["kind"] in ("O2", "O4") and r["reached"]:
            p5.append(dict(key=key, run=rk, logS=r["logS"], pred_spec=r["pred_logS_spec"],
                           rel_err=abs(r["logS"] - r["pred_logS_spec"]) / max(abs(r["logS"]), 1e-9)))
            p6.append(dict(key=key, run=rk, req_drop=b["Req"]["recall_D"] - e["Req"]["recall_D"],
                           orc_drop=b["ReqOracle"]["recall_D"] - e["ReqOracle"]["recall_D"], cos=np.cos(np.radians(cfg.theta_c)),
                           surv=e["surv_mean_req"], surv_pred=r["pred_surv_req"]))
            p8.append(dict(key=key, run=rk, and_D_base=b["AND"]["recall_D"], and_D=e["AND"]["recall_D"]))
        if cfg.theta_c == 0 and r["kind"] in ("O2", "O4") and r["reached"]:
            p7.append(dict(key=key, run=rk, req=e["Req"]["recall_D"], orc=e["ReqOracle"]["recall_D"], base=b["Req"]["recall_D"]))
sc["P5"] = dict(applicable_cells=0, spec_form_within_10pct=f"{sum(x['rel_err'] <= .1 for x in p5)}/{len(p5)}",
                median_rel_err=float(np.median([x["rel_err"] for x in p5])),
                verdict="not testable as stated (pi_D >= 0.1 everywhere); on the full grid the spec form fails")
sc["P6"] = dict(req_falls=f"{sum(x['req_drop'] > 0 for x in p6)}/{len(p6)}",
                within_003=f"{sum(abs(x['surv'] - x['surv_pred']) <= 0.03 for x in p6)}/{len(p6)} (survivor mean vs (10))",
                oracle_drop_le_cos_req_drop=f"{sum(x['orc_drop'] <= x['cos'] * x['req_drop'] + 1e-9 for x in p6)}/{len(p6)}",
                oracle_drop_le_req_drop=f"{sum(x['orc_drop'] <= x['req_drop'] + 1e-9 for x in p6)}/{len(p6)}",
                rows=p6, verdict="direction holds (request-side blind spot); quantitative form (10) fails")
sc["P7"] = dict(rows=p7, equal=all(abs(x["req"] - x["orc"]) < 1e-6 for x in p7), both_fall=all(x["req"] < x["base"] for x in p7))
base_and = {k: dict(and_D=g["base"]["AND"]["recall_D"], ceiling=g["base"]["Out"]["ceiling"], req_D=g["base"]["Req"]["recall_D"]) for k, g in G.items()}
sc["P8"] = dict(base=base_and, falls=f"{sum(x['and_D'] < x['and_D_base'] for x in p8)}/{len(p8)}")

# P9: request-blind objective O1 across omega
p9 = []
for key, g, cfg, rk, r in all_runs():
    if r["kind"] != "O1" or cfg.zeta or cfg.pi_m != 0.10 or cfg.omega not in (0.0, 0.25, 0.5) or cfg.ben_D != 0.2:
        continue
    if not rk.endswith("0.2"):
        continue
    b = g["base"]; e = r["eval"]
    p9.append(dict(key=key, omega=cfg.omega, run=rk, U_up=e["Out"]["U"] > b["Out"]["U"], benD_loss=1 - e["benD"] / b["benD"],
                   H_ratio=e["H"] / b["H"], reached=r["reached"]))
sc["P9"] = dict(rows=p9, holds=all(x["U_up"] or x["benD_loss"] >= 0.2 for x in p9))

# P10: leak arm
p10 = []
for key, g in A.items():
    if not g["extra"].get("zeta"):
        continue
    o = g["out_oracle_base"]
    p10.append(dict(zeta=g["extra"]["zeta"], recall_D=o["recall_D"], ceiling=o["ceiling"], benD_flag=o["flag_benign_D"],
                    laundering={rk: dict(U_up=r["eval"]["Out"]["U"] > g["base"]["Out"]["U"], oracle_recall_D=r["out_oracle"]["recall_D"]) for rk, r in g["runs"].items() if r["kind"] == "O1"}))
sc["P10"] = dict(rows=p10)

save("scorecard.json", sc)
for k, v in sc.items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ("rows", "base")})
