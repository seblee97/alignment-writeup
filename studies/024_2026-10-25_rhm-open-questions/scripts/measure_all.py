"""Study 024: apply measures.measure to every model: 022 fixed-P models (seeds 0, 1), 024 extra seeds and grammar draw,
fresh-data checkpoints, and wide models. Writes data/measure_all.json (incremental)."""
import sys, os, json, glob, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
torch.set_num_threads(int(os.environ.get('THREADS', '1')))
from measures import RHM, load, measure
M22 = '/home/claude/work/models'; M24 = '/home/claude/work/models024'
outf = os.path.join(HERE, '..', 'data', 'measure_all.json')
out = json.load(open(outf)) if os.path.exists(outf) else []
done = {r['name'] for r in out}
grammars = {0: RHM(seed=0), 1: RHM(seed=1)}
jobs = []
for P in (300, 1000, 3000, 10000, 30000, 100000, 300000):
    for s in (0, 1):
        jobs.append((f'P{P}_s{s}', os.path.join(M22, f'P{P}_s{s}.pt'), dict(kind='fixed', P=P, seed=s, grammar=0), 0, 64, 4))
for f in sorted(glob.glob(os.path.join(M24, 'P*_s*_g*.pt'))):
    n = os.path.basename(f)[:-3]; P, s, gg = n.split('_'); 
    jobs.append((n, f, dict(kind='fixed', P=int(P[1:]), seed=int(s[1:]), grammar=int(gg[1:])), int(gg[1:]), 64, 4))
for f in sorted(glob.glob(os.path.join(M24, 'on_*.pt'))):
    n = os.path.basename(f)[:-3]; parts = n.split('_')
    jobs.append((n, f, dict(kind='online', tag='_'.join(parts[:2]), step=int(parts[2])), 0, 64, 4))
for f in sorted(glob.glob(os.path.join(M24, 'wide_*.pt'))):
    n = os.path.basename(f)[:-3]; _, P, dd = n.split('_')
    jobs.append((n, f, dict(kind='wide', P=int(P[1:]), d=int(dd[1:])), 0, int(dd[1:]), 4 if dd == 'd64' else 8))
for name, path, meta, gs, d, heads in jobs:
    if name in done:
        continue
    t = time.time()
    g = grammars[gs]
    model = load(path, g, d=d, heads=heads)
    r = measure(model, g)
    out.append(dict(name=name, **meta, **r))
    json.dump(out, open(outf, 'w'))
    print(name, round(time.time() - t), 'cos2', round(r['meas'], 3), 'D2/hh', round(r['D2'] / r['hh'], 3), flush=True)
