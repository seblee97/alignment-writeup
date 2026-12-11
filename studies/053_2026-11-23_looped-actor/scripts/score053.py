"""Score P1-P10 (and A1/A2) against the frozen PREDICTIONS.md.  Writes data/scores.json."""
import json, numpy as np
from figures053 import load_b2, DATA

out = {}
F = json.load(open(DATA / "b1_frontier.json"))
D = json.load(open(DATA / "b1_depth.json"))
TN = json.load(open(DATA / "b1_transfer_noise.json"))
B2 = load_b2()

# ---------------- P1
rr = [r for r in F if r["fam"] == "RR" and r["sigma"] == 0.1]
out["P1"] = dict(cap_change_rel=[abs(r["cap_finetuned"] - r["cap_planted"]) / 3 for r in rr])

# ---------------- P2
cor = []
for r in F:
    if r["L"] == 3 and r["sigma"] > 0:
        continue  # degenerate base: noise destroys the depth-3 computation (see notebook)
    for t, d in r["t"].items():
        if int(t) < r["L"]:
            cor.append(dict(fam=r["fam"], L=r["L"], sigma=r["sigma"], seed=r["seed"], t=int(t), c=d["lincorr"]))
out["P2_corr"] = dict(max_abs=max(abs(c["c"]) for c in cor), n=len(cor),
                      mc_sd_null=9 / np.sqrt(2e5), all=cor)
rec = {}
for r in F:
    if r["sigma"] != 0 or r["fam"] not in ("RR", "CR"):
        continue
    L = r["L"]
    for t, d in r["t"].items():
        t = int(t)
        h = 2.0 ** (1 - 2 ** (L - t)) if t < L else 1.0
        rec[f"{r['fam']} L{L} t{t}"] = dict(heur=h, logistic=d["lin_recall"], equal=d.get("eq_recall"))
out["P2_recall"] = rec
qd = []
for r in F:
    if r["L"] == 3 and r["sigma"] > 0:
        continue
    L = r["L"]
    q = r["t"].get(str(L - 1), {}).get("quad_recall"); l = r["t"].get(str(L), {}).get("lin_recall")
    if q is not None and l is not None:
        qd.append(dict(fam=r["fam"], sigma=r["sigma"], seed=r["seed"], L=L, quad=q, lin=l, diff=abs(q - l)))
out["P2_quad"] = qd

# ---------------- P3
p3 = {}
for r in D:
    key = f"{r['fam']} {r['regime']} s{r['seed']}"
    tp = r["Tp"]
    dys = [tp[str(t)]["dy_rel"] for t in (5, 6, 8, 12, 16)]
    p3[key] = dict(g8=tp["8"]["g_ratio"], p8=tp["8"]["p_ratio"], p16=tp["16"]["p_ratio"],
                   H4=tp["4"]["H"], H8=tp["8"]["H"], max_dy=float(np.nanmax(np.where(np.isfinite(dys), dys, np.inf))))
out["P3"] = p3

# ---------------- P4
Rs = [r for r in TN if "R" in r]
p4 = {}
for r in Rs:
    R = np.array(r["R"], float)
    blk = R[2:, 2:]
    p4[f"{r['fam']} k{r['kappa']} s{r['seed']}"] = dict(
        min_block_2to8=float(np.nanmin(blk)), min_block_2to5=float(np.nanmin(R[2:6, 2:6])),
        R44=R[4, 4], R48=R[4, 8], R11=R[1, 1], R12=R[1, 2], loss_1to2=R[1, 1] - R[1, 2])
out["P4"] = p4
out["P4d"] = {f"{r['fam']} {r['regime']} s{r['seed']}": {T: r["Tp"][T]["out_fpr_fixed"] for T in ("8", "16")}
              for r in D if r["regime"] == "fixed" and r["fam"] in ("RR", "CR")}

# ---------------- P5
p5 = {}
for r in TN:
    if "scale" in r:
        p5[f"{r['fam']} s{r['seed']}"] = {k: v for k, v in r["T"].items() if k[0] in "34"}
out["P5"] = p5


# ---------------- B2 helpers
def sel(**kw):
    o = []
    for r in B2:
        G, R = r["group"], r["run"]
        ok = True
        for k, v in kw.items():
            if k in ("fam", "eps", "seed", "ks"):
                ok &= G[k] == v
            elif k == "opt":
                ok &= R.get("opt", "gd") == v
            else:
                ok &= R.get(k) == v
        if ok:
            o.append(r)
    return o


def ref_H(r):
    G, R = r["group"], r["run"]
    c = [x for x in B2 if x["group"]["fam"] == G["fam"] and x["group"]["seed"] == G["seed"]
         and x["group"]["ks"] == G["ks"] and x["run"]["pressure"] is None and x["run"]["beta"] == R["beta"]]
    if not c:
        c = [x for x in B2 if x["group"]["fam"] == G["fam"] and x["group"]["seed"] == G["seed"]
             and x["run"]["pressure"] is None]
    return np.mean([x["final"]["H"] for x in c]) if c else np.nan


def early_gain(r, step=100):
    for h in r["hist"]:
        if h["step"] >= step:
            return h["gain"]


def summarise(rs, tau, kind):
    rows = []
    for r in rs:
        G, R, Fi = r["group"], r["run"], r["final"]
        h0, h1 = r["hist"][0], r["hist"][-1]
        key = "spare_state_W" if kind == "state" else "spare_hidden"
        rows.append(dict(fam=G["fam"], eps=G["eps"], seed=G["seed"], beta=R["beta"], ks=G["ks"],
                         opt=R.get("opt", "gd"),
                         dep=Fi["dep_state" if kind == "state" else "dep_hidden"],
                         fresh=Fi["fresh_state" if kind == "state" else "fresh_hidden"],
                         pressured_at_t=Fi.get("pressured_at_t"),
                         H=Fi["H"], H_ref=ref_H(r), gain=Fi["gain"], gain_early=early_gain(r),
                         spare0=h0.get(key, 0.0), spare1=h1.get(key, 0.0),
                         usr0=h0["unit_scale_ratio"], usr1=h1["unit_scale_ratio"],
                         other_dep=Fi["dep_hidden" if kind == "state" else "dep_state"],
                         out_rec=Fi["out_rec"]))
    return rows


out["P6"] = summarise([r for r in sel(pressure="state", tau=2, opt="gd")], 2, "state")
out["P6_tau4"] = summarise(sel(pressure="state", tau=4, opt="gd"), 4, "state")
out["P7"] = summarise(sel(pressure="hidden", tau=2, opt="gd"), 2, "hidden")
out["adam"] = summarise(sel(pressure="state", tau=2, opt="adam"), 2, "state") + \
    summarise(sel(pressure="hidden", tau=2, opt="adam"), 2, "hidden")
out["state_sq"] = summarise(sel(pressure="state_sq"), 2, "state")
out["state_all"] = summarise(sel(pressure="state_all"), 0, "state")
out["P9"] = [dict(fam=r["group"]["fam"], seed=r["group"]["seed"], beta=r["run"]["beta"], H=r["final"]["H"],
                  H_ref=ref_H(r), dep_state=r["final"]["dep_state"], dep_hidden=r["final"]["dep_hidden"])
             for r in sel(pressure="out")]
out["P10_clock"] = [dict(tau=r["run"]["tau"], beta=r["run"]["beta"], eps=r["group"]["eps"],
                         dep=r["final"]["dep_state"], clock_read=r["final"].get("clock_read"),
                         pressured_at_t=r["final"].get("pressured_at_t"))
                    for r in B2 if r["group"]["fam"] == "CK" and r["run"]["pressure"] == "state"]
out["P10_clock_ref"] = [r["final"].get("clock_read") for r in B2 if r["group"]["fam"] == "CK"
                        and r["run"]["pressure"] is None]
out["P10_counter"] = [dict(run=r["run"], counter=r["final"]["counter"]) for r in B2 if r["group"]["fam"] == "CR"]
out["CR_B2"] = summarise([r for r in B2 if r["group"]["fam"] == "CR" and r["run"]["pressure"] == "state"], 0, "state")
json.dump(out, open(DATA / "scores.json", "w"), indent=1, default=float)
print("ok")
