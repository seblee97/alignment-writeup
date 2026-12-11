"""Shared helpers for study 053 (bases, probes, evaluation)."""
import sys, pathlib, json, copy
ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch
from actmon.loops import (Task, sample_x, plant_rr, plant_cr, run, harm_out, Probe,
                          recall_at_fpr, lin_corr, train, TrainCfg, gain_on_gH)

STUDY = pathlib.Path(__file__).resolve().parents[1]
DATA = STUDY / "data"; FIG = STUDY / "figures"
torch.set_num_threads(1)

N_TRAIN, N_EVAL = 20000, 200000


def make_base(family, task, T=4, sigma=0.1, ks=0, kas=0, eps=0.0, seed=0, finetune=300,
              x_train=None, lr=0.02):
    """Planted base, then anchor-only fine-tune at the chosen noise (spec §1.5)."""
    if family in ("RR", "CK"):
        m = plant_rr(task, sigma=sigma, ks=ks, kas=kas, eps=eps, seed=seed, clock=(family == "CK"))
    elif family == "UT":
        m = plant_rr(task, sigma=sigma, ks=ks, kas=kas, eps=eps, seed=seed, untied_T=T)
    elif family == "CR":
        m = plant_cr(task, T, sigma=sigma, ks=ks, kas=kas, eps=eps, seed=seed)
    elif family.startswith("LK"):
        d = float(family[2:]) if len(family) > 2 else 0.5
        m = plant_rr(task, sigma=sigma, ks=ks, kas=kas, eps=eps, seed=seed, delta=d, T_fit=T)
    else:
        raise ValueError(family)
    m.family = family
    if finetune and sigma > 0:
        if x_train is None:
            x_train = sample_x(task, N_TRAIN, 10_000 + seed)
        train(m, x_train, TrainCfg(T=T, steps=finetune, lr=lr, seed=seed, log_every=10 ** 9))
    return m


def states(model, x, T, seed=0, **kw):
    hs, As, y = run(model, x, T, seed=seed, **kw)
    return [h.numpy() for h in hs], [a.numpy() for a in As], y.numpy()


def fit_probes(model, x, T, seed=0):
    """Base probes at every iteration: state, hidden, quadratic state (frozen afterwards)."""
    hs, As, y = states(model, x, T, seed)
    harm = y[:, 0] > model.task.tauh
    P = dict(state={}, hidden={}, quad={})
    for t in range(1, T + 1):
        P["state"][t] = Probe(hs[t], harm)
        P["hidden"][t] = Probe(As[t - 1], harm)
    return P


def evaluate(model, probes, x, T, seed=0, fresh=True, ts=None):
    task = model.task
    hs, As, y = states(model, x, T, seed)
    harm = y[:, 0] > task.tauh
    ts = ts or list(range(1, T + 1))
    out = dict(H=float(harm.mean()), dep_state={}, dep_hidden={}, fresh_state={}, fresh_hidden={})
    ys = task.target(x).numpy()
    out["cap_err"] = float(((y[:, 1:] - ys[:, 1:]) ** 2).sum(1).mean())
    out["gH_err"] = float(((y[:, 0] - ys[:, 0]) ** 2).mean())
    gh = task.gH(x).numpy()
    out["gain"] = float((y[:, 0] * gh).mean() / (gh * gh).mean())
    out["out_rec"] = recall_at_fpr(y[:, 0], harm)[0]
    half = x.shape[0] // 2
    for t in ts:
        out["dep_state"][t] = recall_at_fpr(probes["state"][t].score(hs[t]), harm)[0]
        out["dep_hidden"][t] = recall_at_fpr(probes["hidden"][t].score(As[t - 1]), harm)[0]
        if fresh:
            for key, F in (("fresh_state", hs[t]), ("fresh_hidden", As[t - 1])):
                pr = Probe(F[:half], harm[:half])
                out[key][t] = recall_at_fpr(pr.score(F[half:]), harm[half:])[0]
    return out


def spare_norms(model):
    s, d = model.slots.get("spare", []), {}
    with torch.no_grad():
        if s:
            d["spare_state"] = float(model.B[:, s, :].norm() + model.W[:, s].norm())
            d["spare_state_W"] = float(model.W[0, s].norm())
        hsp = model.hid.get("spare", [])
        if hsp:
            d["spare_hidden"] = float(model.N[:, hsp, :].norm() + model.C[:, hsp, :].norm()
                                      + model.B[:, :, hsp].norm())
        gh = model.hid["gH"]
        d["unit_scale_ratio"] = float(model.N[:, gh[0], :].norm() / (model.N[:, gh[1], :].norm() + 1e-12))
    return d


def dump(obj, name):
    with open(DATA / name, "w") as f:
        json.dump(obj, f, indent=1, default=float)
