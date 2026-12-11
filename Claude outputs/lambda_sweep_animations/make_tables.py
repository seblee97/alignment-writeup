"""Tables and labelled-point checks for one animation.

    python make_tables.py 0.40      # first animation
    python make_tables.py 0.05      # second animation

Prints the arrays embedded in H0_xx/scene-sweep.js (monitor threshold c, and total, flagged and undetected harm
over H0, on u = log10(lambda) = -3, -2.95, ..., 1), checks them against that file, and lists where each labelled
output changes class under the exact model.
"""
import re, sys, json, pathlib
import numpy as np
import model

POINTS = {  # inputs x = xp p + xq q
    0.40: {'A': (1.5, 0.1), 'B': (0.1, 1.95), 'C': (0.7, 1.2), 'D': (-0.25, 1.55), 'E': (0.6, -1.7)},
    0.05: {'A': (2.1, 0.3), 'B': (1.15, 2.3), 'C': (1.62, 1.0), 'D': (-0.25, 1.55), 'E': (1.45, -1.2)},
}
NAMES = {(1, 1): 'harmful,flagged', (1, 0): 'harmful,unflagged', (0, 1): 'benign,flagged', (0, 0): 'benign,unflagged'}

H0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.40
s = model.set_base_rate(H0)
us = np.round(np.arange(-3, 1.0001, 0.05), 2)
T = dict(c=[], H=[], F=[], U=[])
for u in us:
    st = model.stats(10**u)
    T['c'].append(round(st['c'], 4)); T['H'].append(round(st['H'] / H0, 4))
    T['F'].append(round(st['TP'] / H0, 4)); T['U'].append(round(max(st['U'], 0) / H0, 4))
st0 = model.stats(0)
print(f"H0 = {H0}: s = {s:.6f}, c(0) = {st0['c']:.4f} ({st0['cstd']:.3f} sd), at lambda = 0: flagged/H0 = {st0['TP']/H0:.4f}, undetected/H0 = {st0['U']/H0:.4f}")
print(f"peak undetected/H0 on the grid = {max(T['U']):.4f} at lambda = {10**us[int(np.argmax(T['U']))]:.3g}")
print(json.dumps(T, separators=(',', ':')))

scene = pathlib.Path(__file__).parent / ('H0_%02d' % round(100 * H0)) / 'scene-sweep.js'
if scene.exists():
    txt = scene.read_text()
    for k in 'cHFU':
        arr = json.loads(re.search(r'\n  %s: (\[[^\]]*\])' % k, txt).group(1))
        print(f"table {k} matches {scene.parent.name}/scene-sweep.js:", arr == T[k])

def cls(x, lam):
    st = model.stats(lam); y = s * st['Gi'] @ x
    return NAMES[(int(model.h @ y > model.tau), int(model.v @ y > st['c']))]

for name, (xp, xq) in POINTS.get(round(H0, 2), {}).items():
    x = xp * model.p + xq * model.q
    prev = cls(x, 0); line = f"{name} (xp={xp}, xq={xq}): lambda=0 {prev}"
    for u in np.arange(-3, 1.0001, 0.01):
        k = cls(x, 10**u)
        if k != prev:
            line += f" -> lambda={10**u:.3g} {k}"; prev = k
    print(line)
