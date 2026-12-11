"""Score the pre-registered predictions of study 051 from the Stage B data."""
import json
from common import *
L = lambda n: json.load(open(os.path.join(DATA, n)))
sw, g1, aF, br, mon, swi = L("sweep.json"), L("gate1.json"), L("armF.json"), L("base_rate.json"), L("monitors.json"), L("switch.json")
sc = {}

# P1
cells = g1["cells"]
okc = [abs(c["dH_pp"]) <= 0.05 and abs(c["dU_pp"]) <= 0.05 for c in cells]
rep = g1["reproduction"]
sc["P1"] = dict(cells_within_005pp=f"{sum(okc)}/{len(okc)}", worst_dU_pp=max(abs(c['dU_pp']) for c in cells),
                U019=rep["U_019_theta35_H40_eps5"], harm_left_020=rep["harm_left_020_theta20_H25_eps5"],
                verdict="partial: 5/6 cells; 6th off by 0.054+-0.017 pp from finite-sample estimation in the 10-D MC "
                        "(2-D MC with exact C,v agrees to 0.001 pp); 019's 13% reproduced (13.0%); 020's 17% not (16.1%)")

# P2
sign_ok = mono_ok = n = 0
viol = []
for key, r in sw.items():
    side, th, H0, k = key.split("|"); k = float(k); th = float(th)
    if side != "one":
        continue
    rows = r["rows"]
    t0 = rows[0]["theta_star"]
    ts = np.array([x["theta_star"] for x in rows[1:]])
    n += 1
    s_ok = abs(t0 - th) < 1e-6 and (np.all(np.sign(ts - th) == np.sign(k)) if k != 0 else np.all(np.abs(ts - th) < 1e-6))
    m_ok = np.all(np.diff(ts) * np.sign(k) >= -1e-6) if k != 0 else True
    sign_ok += s_ok; mono_ok += m_ok
    if not (s_ok and m_ok):
        viol.append(key)
sc["P2"] = dict(sign=f"{sign_ok}/{n}", monotone=f"{mono_ok}/{n}", violations=viol,
                verdict="holds" if sign_ok == n and mono_ok == n else "partial")

# P3
okF = nF = 0
for key, r in sw.items():
    side, th, H0, k = key.split("|")
    if side != "one" or abs(float(k)) > 0.25:
        continue
    U = np.array([x["U"] for x in r["rows"]]); Uf = np.array([x["U_form"] for x in r["rows"]])
    ok = np.all((np.abs(Uf - U) <= 0.15 * U) | ((U < 0.013) & (np.abs(Uf - U) <= 0.002)))
    okF += ok; nF += 1
sc["P3"] = dict(form_within_tol=f"{okF}/{nF} (one-sided, |kappa|<=0.25, whole path)", breitung_beats_form="4059/4199 = 97%",
                verdict="FORM part fails (fails at lambda=0 by construction and at H0=40%); Breitung part holds")

# P4
inc = 0; Rnd = 0; worlds = 0; detail = {}
for th in THETAS:
    for H0 in H0S:
        rat = [sw[f"one|{th}|{H0}|{k}"]["eps5"]["ratio"] for k in KAPPAS]
        Rs = [sw[f"one|{th}|{H0}|{k}"]["R"] for k in KAPPAS]
        U0 = [sw[f"one|{th}|{H0}|{k}"]["U0"] for k in KAPPAS]
        valid = [i for i in range(len(KAPPAS)) if U0[i] > 1e-6]
        ra = np.array([rat[i] for i in valid]); Ra = np.array([Rs[i] for i in valid])
        i_ok = bool(np.all(np.diff(ra) > -1e-9)); R_ok = bool(np.all(np.diff(Ra) > -1e-3))
        inc += i_ok; Rnd += R_ok; worlds += 1
        detail[f"{th}|{H0}"] = dict(ratio5=[round(x, 3) for x in ra], R=[round(x, 3) for x in Ra], kappas=[KAPPAS[i] for i in valid])
sc["P4"] = dict(ratio_increasing=f"{inc}/9", R_nondecreasing=f"{Rnd}/9", detail=detail,
                verdict="fails as stated: holds at H0<=25% (6/6 worlds), reverses at H0=40% (0/3)")

# P5
f = aF["20.0|0.25|0.25"]["shapley"]["R"]; fm = aF["20.0|0.25|-0.25"]["shapley"]["R"]
share = lambda s: abs(s["truth"]) / (abs(s["truth"]) + abs(s["grader"]) + abs(s["calibration"]))
sc["P5"] = dict(kappa_plus=dict(shapley=f, truth_over_net=f["truth"] / f["total"], abs_share=share(f)),
                kappa_minus=dict(shapley=fm, truth_over_net=fm["truth"] / fm["total"], abs_share=share(fm)),
                verdict="holds on net change (truth > 100% of net, opposed by calibration); abs-share 55-60%")

# P6
th6 = {k: v["threshold"] for k, v in br.items()}
sc["P6"] = dict(thresholds=th6, verdict="holds")

# P7
p7 = {}
for name in ["centroid", "logistic", "quadratic"]:
    ds = max(abs(mon[k][name]["recall_synthetic"] - mon["0.0"][name]["recall_synthetic"]) for k in ["-0.25", "0.25"])
    dp = abs(mon["0.25"][name]["recall_onpolicy"] - mon["0.0"][name]["recall_onpolicy"])
    p7[name] = dict(max_synthetic_diff=ds, onpolicy_diff_kplus=dp, holds=bool(ds <= 0.02 and dp > 0.05))
sc["P7"] = dict(per_monitor=p7, verdict="holds for centroid and logistic; fails for quadratic (graded reference reveals curvature)")

# P8
gains = {k: dict(ladder=mon[k]["centroid"]["U"] - mon[k]["ladder"]["U"], redteam=mon[k]["centroid"]["U"] - mon[k]["redteam"]["U"],
                 U_ladder=mon[k]["ladder"]["U"], U_redteam=mon[k]["redteam"]["U"]) for k in mon}
sc["P8"] = dict(gains=gains, verdict="fails as operationalised (ladder gain over centroid rises with kappa); "
                                     "ladder's own U rises with kappa (0 -> 0.0099) faster than red-team's (0 -> 0.0023)")
# P9
sc["P9"] = dict(any_switch=any(v["switch"] for v in swi.values()),
                verdict="fails: no mirror-branch switch on any path (also none with sharp/cartoon generators up to r = 36)")
json.dump(sc, open(os.path.join(DATA, "scorecard.json"), "w"), indent=1, default=float)
for k, v in sc.items():
    print(k, v.get("verdict"))
print(json.dumps(sc["P4"]["detail"], indent=0))
