import numpy as np
class RHMg:
    def __init__(self, v=16, m=4, s=3, seed=0):
        self.v, self.m, self.s = v, m, s
        rng = np.random.default_rng(seed)
        flat = rng.choice(v ** s, size=v * m, replace=False)
        self.leaf_rules = np.array([np.unravel_index(f, (v,) * s) for f in flat]).reshape(v, m, s)
        flat = rng.choice(v ** s, size=v * m, replace=False)
        self.root_rules = np.array([np.unravel_index(f, (v,) * s) for f in flat]).reshape(v, m, s)
