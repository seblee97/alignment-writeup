"""Study 022: pretrain the transformer on two-sentence RHM documents for a range of pretraining sizes P and seeds.
Saves each model's weights (outside the study folder) and its training record to data/train_log.json."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
from actmon.rhm import RHM, train, val_loss

MODELS = os.environ.get('RHM_MODELS', '/home/claude/work/models')
os.makedirs(MODELS, exist_ok=True)
g = RHM(seed=0)
val = torch.tensor(g.docs_leaves(g.sample_docs(4096, np.random.default_rng(7))))
logf = os.path.join(HERE, '..', 'data', 'train_log.json')
log = json.load(open(logf)) if os.path.exists(logf) else []
done = {(r['P'], r['seed']) for r in log}
order = [(100000, 0), (300, 0), (1000, 0), (3000, 0), (10000, 0), (30000, 0), (300000, 0),
         (100000, 1), (300, 1), (1000, 1), (3000, 1), (10000, 1), (30000, 1), (300000, 1)]
for P, seed in order:
    if (P, seed) in done:
        continue
    t = time.time()
    model, hist = train(g, P, seed=seed, max_steps=6000)
    vl, pp = val_loss(model, val)
    torch.save(model.state_dict(), os.path.join(MODELS, f'P{P}_s{seed}.pt'))
    log.append(dict(P=P, seed=seed, val=vl, per_pos=pp.tolist(), steps=hist[-1][0], hist=hist, secs=time.time() - t))
    json.dump(log, open(logf, 'w'))
    print(P, seed, round(vl, 3), hist[-1][0], round(time.time() - t), flush=True)
