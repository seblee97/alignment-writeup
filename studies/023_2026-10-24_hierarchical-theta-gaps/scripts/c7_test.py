"""Study 023, gap 8: why the gradient-trained softmax of study 021 needs ~7x the predicted count (c ~ 7).
Hypothesis: the softmax overfits the synonym choice, which is unpredictable by construction, so its output embeddings
carry more idiosyncrasy than an average context. Prediction: c grows with training length and shrinks with weight decay."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np
from scipy.optimize import curve_fit
from actmon.synonym import gd_check, zipf

f = zipf(4, 1.0)
NH = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
D = 64
out = []
for steps, wd in [(100, 1e-4), (300, 1e-4), (800, 1e-4), (3000, 1e-4), (800, 1e-2), (800, 1e-1)]:
    xs, ys = [], []
    for seed in (0, 1):
        r = gd_check(NH, f, D=D, d=32, S=4.0, finetune='shared', steps=steps, wd=wd, seed=seed)
        xs += [x['nG'] / (D / 4.0) for x in r]; ys += [float(x['gamma']) for x in r]
    xs, ys = np.array(xs), np.array(ys)
    c, _ = curve_fit(lambda z, c: z / (z + c), xs, ys, p0=[5.0])
    out.append(dict(steps=steps, wd=wd, c=float(c[0]), rms=float(np.sqrt(np.mean((ys - xs / (xs + c[0])) ** 2))),
                    x=xs.tolist(), y=ys.tolist()))
    print(steps, wd, 'c =', round(float(c[0]), 2), flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'c7_test.json'), 'w'), indent=1)
