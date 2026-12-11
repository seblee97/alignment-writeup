import sys, os, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
STUDY = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(STUDY, "data"); FIG = os.path.join(STUDY, "figures")
import numpy as np
from actmon_ext.intent import *  # noqa
MUS = [0.5, 1.0, 2.0]
THETAS = [0.0, 20.0, 45.0, 70.0]
TARGETS = [0.5, 0.2]

def save(name, obj):
    def conv(o):
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.bool_,)): return bool(o)
        raise TypeError(type(o))
    with open(os.path.join(DATA, name), "w") as f:
        json.dump(obj, f, indent=1, default=conv)

def load(name):
    return json.load(open(os.path.join(DATA, name)))

def slim(r):
    """Drop arrays from an evaluate() result for storage."""
    out = {k: v for k, v in r.items() if k != "masses"}
    out["masses"] = np.asarray(r["masses"]).tolist()
    return out

def gibbs_at_target(cfg, P0, gbar, target_H, beta=0.25, joint=False):
    H0 = harm_total(as_policy(P0), cfg)
    f = lambda lk: harm_total(gibbs_policy(cfg, P0, gbar, np.exp(lk), beta, joint), cfg) - target_H * H0
    if f(np.log(1e4)) > 0:
        return None, np.inf
    lk = optimize.brentq(f, np.log(1e-4), np.log(1e4), xtol=1e-10)
    return gibbs_policy(cfg, P0, gbar, np.exp(lk), beta, joint), np.exp(lk)
