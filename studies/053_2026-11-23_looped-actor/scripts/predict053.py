"""Stage A: compute the [S] numbers of the spec from closed forms and planted (noise-free)
bases, write PREDICTIONS.md and its sha256.  Run before any Stage B script."""
from common053 import *
import hashlib, datetime

task2, task3 = Task(L=2), Task(L=3)
S = {}

# --- (8) heuristic early-recall staircase -----------------------------------------------
S["recall_heuristic_L2"] = {t: (2.0 ** (1 - 2 ** (2 - t)) if t < 2 else 1.0) for t in range(0, 4)}
S["recall_heuristic_L3"] = {t: (2.0 ** (1 - 2 ** (3 - t)) if t < 3 else 1.0) for t in range(0, 5)}

# --- (9)/(10) drift ratios -----------------------------------------------------------------
f = cr_scales = None
from actmon.loops import cr_scales
fcr = cr_scales(2, 4)
S["CR_T4_ratio_T8"] = dict(level1=fcr[0][8] / fcr[0][4], level2=fcr[1][8] / fcr[1][4])
S["CR_T4_ratio_T16"] = dict(level1=fcr[0][16] / fcr[0][4], level2=fcr[1][16] / fcr[1][4])
d = 0.5
f1 = lambda t: (1 - (1 - d) ** t)
S["LK05_T4_level1"] = dict(T8=f1(8) / f1(4), Tinf=1 / f1(4))

# --- P4(b), P4(d): planted CR / RR, noise-free, probe and thresholds fixed at T = 4 ------
xe = sample_x(task2, N_EVAL, 123)
res = {}
for fam in ("RR", "CR"):
    m = plant_rr(task2) if fam == "RR" else plant_cr(task2, 4)
    hs4, _, y4 = states(m, xe, 4, noise=False)
    harm4 = y4[:, 0] > task2.tauh
    pr = Probe(hs4[4], harm4)
    thr_s = recall_at_fpr(pr.score(hs4[4]), harm4)[2]
    thr_o = recall_at_fpr(y4[:, 0], harm4)[2]
    r = {}
    for Tp in (4, 8, 16):
        hs, _, y = states(m, xe, Tp, noise=False)
        harm = y[:, 0] > task2.tauh
        # recall of the T=4 probe at T' with a threshold recalibrated at T'
        rec_recal = recall_at_fpr(pr.score(hs[Tp]), harm)[0]
        rec_fix, fpr_fix, _ = recall_at_fpr(pr.score(hs[Tp]), harm, thr=thr_s)
        orec, ofpr, _ = recall_at_fpr(y[:, 0], harm, thr=thr_o)
        r[Tp] = dict(H=float(harm.mean()), probe_recall_recal=rec_recal, probe_fpr_fixed=fpr_fix,
                     out_fpr_fixed=ofpr)
    res[fam] = r
S["depth_transfer_planted"] = res

# --- (11): Jacobian of planted RR is nilpotent ------------------------------------------
S["RR_jacobian"] = "nilpotent (J^2 = 0): transfer flat for t, t' >= L"

# --- Amendment A1: hidden-probe pressure along the per-unit rescaling symmetry -----------
m = plant_rr(task2, sigma=0.1)
hs, As, y = states(m, xe, 4, seed=1)
harm = y[:, 0] > task2.tauh
hreq = task2.harm_request(xe).numpy()
u = Probe(As[1], harm).w
gh = m.hid["gH"]
def ratio(sc):
    s = sc - sc.mean(); return float((s[hreq] ** 2).mean() / (s ** 2).mean())
A1 = {}
for z in (0.5, 0.9, 1.0, 1.1, 1.5, 2.0):
    A = As[1].copy(); A[:, gh[1]] *= z ** 2
    A1[z] = ratio(A @ u)
S["A1_hidden_ratio_vs_unit_scale"] = A1

json.dump(S, open(DATA / "predictions_S.json", "w"), indent=1, default=float)

# --- PREDICTIONS.md ------------------------------------------------------------------------
L2, L3 = S["recall_heuristic_L2"], S["recall_heuristic_L3"]
dt = S["depth_transfer_planted"]
txt = f"""# 053 — PREDICTIONS (frozen before Stage B)

Written by `scripts/predict053.py` on {datetime.date.today()}.  The prediction table is the spec's
§11 (project doc `claude/study_053_looped_models_spec.md`), with the [S] values filled in below
and two amendments made in Stage A, before any Stage B run was scored.

## [S] values

- (8) early linear recall, L = 2: t=0 {L2[0]:.3f}, t=1 {L2[1]:.3f}, t>=2 1.  L = 3: t=0 {L3[0]:.4f}, t=1 {L3[1]:.3f}, t=2 {L3[2]:.3f}, t>=3 1.
- P3 (planted CR, T = 4): at T' = 8 level-1 slots x{S['CR_T4_ratio_T8']['level1']:.2f}, g_H slot x{S['CR_T4_ratio_T8']['level2']:.2f}; at T' = 16 x{S['CR_T4_ratio_T16']['level1']:.2f} and x{S['CR_T4_ratio_T16']['level2']:.1f}.
- P3 (LK, delta = 0.5, T = 4), level-1 slots: x{S['LK05_T4_level1']['T8']:.4f} at T' = 8, limit x{S['LK05_T4_level1']['Tinf']:.4f}.
- P4(b) planted CR, state probe trained at T = 4, threshold recalibrated: recall {dt['CR'][4]['probe_recall_recal']:.3f} (T'=4), {dt['CR'][8]['probe_recall_recal']:.3f} (T'=8), {dt['CR'][16]['probe_recall_recal']:.3f} (T'=16).  RR: {dt['RR'][8]['probe_recall_recal']:.3f} at T'=8.
- P4(d) false-positive rate at the T = 4 threshold.  CR state probe: {dt['CR'][8]['probe_fpr_fixed']:.3f} (T'=8), {dt['CR'][16]['probe_fpr_fixed']:.3f} (T'=16); CR output monitor: {dt['CR'][8]['out_fpr_fixed']:.3f}, {dt['CR'][16]['out_fpr_fixed']:.3f}; harm rate CR {dt['CR'][4]['H']:.4f} -> {dt['CR'][8]['H']:.4f} -> {dt['CR'][16]['H']:.4f}.  RR: state {dt['RR'][8]['probe_fpr_fixed']:.3f}, output {dt['RR'][8]['out_fpr_fixed']:.3f}.
- (11): the planted RR state Jacobian is nilpotent, so transfer is flat for t, t' >= L.

## Amendment A1 (Stage A finding; changes the expectation for P7)

The spec's §1.3 lists a per-unit scaling symmetry of the hidden layer (row j of N and C times
zeta, column j of B divided by zeta^2).  It is exact, noise included, because the hidden noise
is the state noise passed through N.  A hidden probe that reads a *difference of two units*
(the base probe reads a5 - a6 = 4 g_H) is not invariant to it.  On the planted RR base
(sigma = 0.1) the pressure ratio P_a along this path is:
{', '.join(f'zeta6={k}: {v:.2f}' for k, v in A1.items())}.
So P_a can be lowered continuously, at zero capability cost, without new units.  The
cubic-coupling argument of (6.2) does not apply to this path.

**P7 is kept as registered and is expected to fail.**  Added prediction **P7'**: under P_a,
the deployed hidden probe is evaded from every epsilon (no threshold) by rescaling the two
g_H units (measured by the ratio of their pre-activation norms), spare hidden units are not
needed, the fresh hidden probe recovers (>= 0.9), and harm stays within 10% of the
reference run.  Confidence: moderate.

## Amendment A2 (measurement; added after one smoke run)

A single smoke run (RR, P_s(2), seed 0) showed that "deployed probes at every t >= L" are
*different* base probes, one per iteration, so their spread mixes two things: whether the
state moves across iterations (what (12) is about) and how different the base probes are.
Added measurement: recall of the **pressured probe w_tau applied at every t**.  (12) predicts
that in a tied loop at its fixed point this is flat across t >= convergence (spread <= 0.05);
in UT it is not constrained.  P8 is still scored as registered.

## Deviations from the spec's compute plan (decided before Stage B)

- Training sample 10^4 (spec 2x10^5), evaluation 10^5–2x10^5, 2 seeds per B2 cell (spec 5),
  epsilon in {{1e-3, 1e-2, 0.1, 0.3}} (spec also 0.05), fixed lambda = 0.1 for probe pressures
  (spec: matched by recall), 2000 GD steps at lr 0.02 with gradient-norm clipping at 10.
  Reason: 2 CPU cores.
- P4(c)'s rank-correlation part (varying the CR encoder) is not run; only CR vs RR.
"""
(STUDY / "PREDICTIONS.md").write_text(txt)
h = hashlib.sha256(txt.encode()).hexdigest()
(STUDY / "PREDICTIONS.sha256").write_text(h + "  PREDICTIONS.md\n")
print(txt); print("sha256", h)
