"""Study 021, check 5: gradient-trained bilinear softmax model. Saves data/gd_sweep.json."""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src'))
import numpy as np
from actmon.synonym import gd_check, zipf

f = zipf(4, 1.0)
NH = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
rows = []
for D, ft in [(32, 'shared'), (64, 'shared'), (128, 'shared'), (64, 'all')]:
    for seed in range(3):
        for r in gd_check(NH, f, D=D, d=32, S=4.0, finetune=ft, steps=800, seed=seed):
            rows.append(dict(D=D, finetune=ft, seed=seed, NH=r['NH'], nG=r['nG'], gamma=float(r['gamma']), nstar=D / 4.0))
        print(D, ft, seed, flush=True)
json.dump(dict(f=f.tolist(), S=4.0, d=32, steps=800, rows=rows), open(os.path.join(os.path.dirname(__file__), '..', 'data', 'gd_sweep.json'), 'w'), indent=1)
