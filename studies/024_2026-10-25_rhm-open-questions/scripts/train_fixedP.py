"""Study 024: more seeds (2, 3) at P = 1e5 and 3e5 and a second grammar draw (grammar seed 1, P = 3e5) under the 022 protocol
(max 6000 steps, evaluation every 250 steps). Weights to RHM024_MODELS; log to data/train_fixedP.json."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, train, val_loss
MODELS = os.environ.get('RHM024_MODELS', '/home/claude/work/models024')
logf = os.path.join(HERE, '..', 'data', 'train_fixedP.json')
log = json.load(open(logf)) if os.path.exists(logf) else []
done = {(r['P'], r['seed'], r['grammar']) for r in log}
jobs = [(300000, 2, 0), (300000, 0, 1), (100000, 3, 0)]
for P, seed, gs in jobs:
    if (P, seed, gs) in done:
        continue
    g = RHM(seed=gs)
    val = torch.tensor(g.docs_leaves(g.sample_docs(4096, np.random.default_rng(7))))
    t = time.time()
    model, hist = train(g, P, seed=seed, max_steps=6000)
    vl, pp = val_loss(model, val)
    torch.save(model.state_dict(), os.path.join(MODELS, f'P{P}_s{seed}_g{gs}.pt'))
    log.append(dict(P=P, seed=seed, grammar=gs, val=vl, per_pos=pp.tolist(), steps=hist[-1][0], secs=time.time() - t))
    json.dump(log, open(logf, 'w'))
    print(P, seed, gs, round(vl, 3), round(time.time() - t), flush=True)
