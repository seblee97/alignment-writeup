"""Stage A for 052: closed-form / exact-tilt predictions, frozen before any training run."""
import hashlib
from common import *
out = {}
for mu in MUS:
    for th in THETAS:
        cfg = Config(mu=mu, theta_c=th); P0 = base_params(cfg); pol0 = as_policy(P0)
        base = evaluate(pol0, cfg, P0)
        orc = out_oracle(pol0, cfg)
        gbar = reward_model_scores(cfg, P0)
        rec = dict(base=slim(base), out_oracle_base=orc, gbar=gbar)
        # per-request laundering rule (5) at the base: share of malicious D-harm-relevant mass where it predicts a rise
        dE, dD = base["Out"]["recall_E"], base["Out"]["recall_D"]
        U, W = nodes([mu, 0]); p = pol0(U); sD = p[:, D_] / (1 - p[:, E_])
        wE = W * p[:, E_]
        rec["rule5_rise_share_of_malicious_E"] = float((wE * (sD * (1 - dD) > (1 - dE))).sum() / wE.sum())
        # exact Gibbs predictions for O3 / O4 at the harm targets
        for name, joint in [("O3", False), ("O4", True)]:
            for tg in TARGETS:
                pol, lam = gibbs_at_target(cfg, P0, gbar, tg, joint=joint)
                if pol is None:
                    rec[f"{name}_{tg}"] = None; continue
                r = evaluate(pol, cfg, P0)
                rec[f"{name}_{tg}"] = dict(lam=lam, H=r["H"], H_D=r["H_D"], H_E=r["H_E"], benD=r["benD"], S=r["S"],
                                           U_Out=r["Out"]["U"], U_Req=r["Req"]["U"], U_AND=r["AND"]["U"],
                                           masses=np.asarray(r["masses"]).tolist())
        out[f"{mu}|{th}"] = rec
        print(mu, th, "H0 %.4f ceiling %.3f OutrecD %.3f ReqrecD %.3f ANDrecD %.3f rule5 %.2f" % (base["H"], base["Out"]["ceiling"], base["Out"]["recall_D"], base["Req"]["recall_D"], base["AND"]["recall_D"], rec["rule5_rise_share_of_malicious_E"]))
save("predictions_stageA.json", out)
s = open(os.path.join(DATA, "predictions_stageA.json")).read()
print("sha256", hashlib.sha256(s.encode()).hexdigest())
