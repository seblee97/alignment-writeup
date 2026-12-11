"""P9 follow-up (exploratory): mirror-branch switch with sharper generators (higher selectivity)."""
import json
from common import *
out = {}
for gen, (a, sg) in {"sharp": (2.0, 0.5), "cartoon": (4.0, 0.5)}.items():
    for k in [0.25, 0.5]:
        w, tau, ev = setup(20, .25, k, "two", a_gen=a, sigma=sg)
        lams = lam_grid(ev, n=300)
        rows = []
        for L in lams:
            o = outcome(w, ev, L)
            dp = design_point(w, tau, o.Sigma)
            rows.append(dict(lam=L, eps=o.eps, U=o.U, H=o.H, b=dp["b"], th=dp["theta_star"],
                             r=(1 + L * ev.C[0, 0]) / (1 + L * ev.C[1, 1])))
        bs = np.array([r["b"] for r in rows][1:])
        j = np.where(np.diff(np.sign(bs)) < 0)[0]
        sw = rows[j[0] + 2] if len(j) else None
        out[f"{gen}|{k}"] = dict(rows=rows, switch=sw)
        print(gen, k, "switch at" if sw else "no switch", {kk: round(v, 3) for kk, v in sw.items()} if sw else "",
              "r_max %.1f" % rows[-1]["r"])
json.dump(out, open(os.path.join(DATA, "switch_sharp_generators.json"), "w"), default=float)
